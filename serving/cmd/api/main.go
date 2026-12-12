// Command api is RecLoop's online HTTP service (design §3, §4, §5, §7, §8, §13.1).
//
// Configuration (environment; defaults in parentheses):
//
//	API_ADDR               listen address (127.0.0.1:18080)
//	DATABASE_URL           PostgreSQL (postgres://recloop:recloop@localhost:15432/recloop?sslmode=disable)
//	REDIS_URL              state Redis: user state, spend and frequency counters; never evicts
//	                       (redis://localhost:16390/0)
//	CACHE_REDIS_URL        cache Redis: result pages and the candidate cache; evicts the least
//	                       recently used (redis://localhost:16391/0). Never the state instance:
//	                       pages would fill it, so there is no fallback to REDIS_URL.
//	MODEL_SERVER_ADDR      gRPC model server (127.0.0.1:18081)
//	RECLOOP_BUNDLE         bundle directory (artifacts/bundles/current): the startup version;
//	                       model_versions' active version wins when there is one (M4)
//	RECLOOP_BUNDLES_DIR    where versions live by name (the startup bundle's parent)
//	MODEL_SERVER_ADMIN_URL the model server's admin port (http://127.0.0.1:18082): releases
//	                       load and switch versions there, the admin page sets faults
//	RANK                   on (default): the model server's Rank for bundles with ranking
//	                       models (features, LightGBM, pCTR); off: RRF and the fixed pCTR only
//	RANKER                 the default ranker when the rank experiment does not set one
//	                       (rrf; or lightgbm)
//	EVENTS_MODE            redpanda: events go to the event log (default); direct: written to
//	                       PostgreSQL and Redis synchronously, M1's path, no Redpanda needed
//	KAFKA_BROKERS          Redpanda seed brokers, comma-separated (localhost:19092)
//	RECLOOP_RESILIENCE     full (default) or naive: no deadline, budgets, breakers or
//	                       degradation (the baseline of the fault experiments, design §5.2)
//	CANDIDATE_CACHE        on (default) or off
//	BUDGET_*_MS            request budget: TOTAL 100, USER_CONTEXT 5, CACHE_GET 3, RECALL 35,
//	                       RANK 25, ADS 10, TAIL 10 (design §4.1, §5.1)
//	ADS                    on (default): sponsored slots 3 and 9 of the home feed and
//	                       /internal/ads/select (design §9.2); off: none
//	AD_TOKEN_KEYS          ad_token keys, kid:secret[,kid:secret...] (no keys: no ads)
//	ADS_SAFETY_MARGIN_CLICKS  stop a campaign when its budget left is at most this many clicks
//	                       at its bid (5); an ads-layer experiment's "safety_margin_clicks"
//	                       overrides it per user
//	ADS_PACING             off (default) or on: spread a campaign's daily budget over its
//	                       flight window ("pacing" in the ads-layer experiment)
//	ADS_FIXED_PCTR         the stub pCTR every ad gets (0.01); ADS_MIN_PCTR the floor (0.001)
//	BREAKER_WINDOW         time:10s:20:10 (default, design §5.1: >= 50 % of the calls of the
//	                       last 10 s with at least 20 calls, or 10 failures in a row) or
//	                       calls:20 (the last 20 calls); open 10 s, 5 half-open probes. A fifth
//	                       field sets the probes: time:10s:20:25:2 (make load's comparison rule)
//	SASREC_TIMEOUT_MS      SASRec recall timeout, capped by the recall budget (35)
//	TEXT_TIMEOUT_MS        text-similarity recall timeout (35)
//	ACCESS_LOG             1 (default): one log line per request; 0 for load tests
//	LOG_LEVEL              debug, info (default), warn, error
//	OTEL_EXPORTER_OTLP_ENDPOINT, OTEL_TRACES_SAMPLER(_ARG)   tracing (off when unset)
package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/redis/go-redis/v9"
	"github.com/twmb/franz-go/pkg/kgo"
	"go.opentelemetry.io/contrib/instrumentation/google.golang.org/grpc/otelgrpc"
	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"

	pb "github.com/heyemlee/recloop/serving/gen/recloop/modelserver/v1"
	"github.com/heyemlee/recloop/serving/internal/ads"
	"github.com/heyemlee/recloop/serving/internal/adtoken"
	"github.com/heyemlee/recloop/serving/internal/aggregator"
	"github.com/heyemlee/recloop/serving/internal/api"
	"github.com/heyemlee/recloop/serving/internal/bundle"
	"github.com/heyemlee/recloop/serving/internal/cache"
	"github.com/heyemlee/recloop/serving/internal/catalog"
	"github.com/heyemlee/recloop/serving/internal/events"
	"github.com/heyemlee/recloop/serving/internal/experiment"
	"github.com/heyemlee/recloop/serving/internal/itemctr"
	"github.com/heyemlee/recloop/serving/internal/metrics"
	"github.com/heyemlee/recloop/serving/internal/mixer"
	"github.com/heyemlee/recloop/serving/internal/ranking"
	"github.com/heyemlee/recloop/serving/internal/recall"
	"github.com/heyemlee/recloop/serving/internal/release"
	"github.com/heyemlee/recloop/serving/internal/resilience"
	"github.com/heyemlee/recloop/serving/internal/store"
	"github.com/heyemlee/recloop/serving/internal/tracing"
	"github.com/heyemlee/recloop/serving/internal/userstate"
)

// TextModel is the sentence encoder behind items.text_emb (ml/data/text_embed.py).
const TextModel = "bge-small-en-v1.5"

func env(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func envMillis(key string, def int) time.Duration {
	if n, err := strconv.Atoi(os.Getenv(key)); err == nil && n > 0 {
		return time.Duration(n) * time.Millisecond
	}
	return time.Duration(def) * time.Millisecond
}

func logLevel() slog.Level {
	var l slog.Level
	if err := l.UnmarshalText([]byte(env("LOG_LEVEL", "info"))); err != nil {
		return slog.LevelInfo
	}
	return l
}

func main() {
	log := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: logLevel()}))
	if err := run(log); err != nil {
		log.Error("api stopped", "err", err)
		os.Exit(1)
	}
}

func plan() resilience.Plan {
	d := resilience.DefaultPlan
	return resilience.Plan{
		Total:       envMillis("BUDGET_TOTAL_MS", int(d.Total.Milliseconds())),
		UserContext: envMillis("BUDGET_USER_CONTEXT_MS", int(d.UserContext.Milliseconds())),
		CacheGet:    envMillis("BUDGET_CACHE_GET_MS", int(d.CacheGet.Milliseconds())),
		Recall:      envMillis("BUDGET_RECALL_MS", int(d.Recall.Milliseconds())),
		Rank:        envMillis("BUDGET_RANK_MS", int(d.Rank.Milliseconds())),
		Ads:         envMillis("BUDGET_ADS_MS", int(d.Ads.Milliseconds())),
		Tail:        envMillis("BUDGET_TAIL_MS", int(d.Tail.Milliseconds())),
	}
}

func envFloat(key string, def float64) (float64, error) {
	v := os.Getenv(key)
	if v == "" {
		return def, nil
	}
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", key, err)
	}
	return f, nil
}

// adServer sets up the sponsored slots (design §9.2): the campaign index (refreshed every
// ads.RefreshEvery in the background), the token keys, the stub pCTR and the default policy.
func adServer(ctx context.Context, bg context.Context, st *store.Store, log *slog.Logger) (*api.AdServer, error) {
	if env("ADS", "on") == "off" {
		return nil, nil
	}
	if os.Getenv(adtoken.EnvKeys) == "" {
		log.Warn(adtoken.EnvKeys + " is not set: no sponsored slots")
		return nil, nil
	}
	keys, err := adtoken.KeysFromEnv()
	if err != nil {
		return nil, err
	}
	margin, err := strconv.Atoi(env("ADS_SAFETY_MARGIN_CLICKS", "5"))
	if err != nil || margin < 0 {
		return nil, errors.New("ADS_SAFETY_MARGIN_CLICKS must be a non-negative integer")
	}
	pctr, err := envFloat("ADS_FIXED_PCTR", 0.01)
	if err != nil {
		return nil, err
	}
	minPCTR, err := envFloat("ADS_MIN_PCTR", 0.001)
	if err != nil {
		return nil, err
	}
	index := ads.NewIndex(func(ctx context.Context, today time.Time) ([]ads.Campaign, error) {
		return st.Campaigns(ctx, nil, today)
	}, time.Now, log)
	if err := index.Refresh(ctx); err != nil {
		log.Warn("campaigns not loaded yet; no ads until they are", "err", err)
	}
	go index.Run(bg, ads.RefreshEvery)
	return &api.AdServer{
		Index: index, PCTR: ads.FixedPCTR(pctr), Keys: keys,
		Policy: ads.Policy{SafetyMarginClicks: int32(margin), Pacing: env("ADS_PACING", "off") == "on", MinPCTR: minPCTR},
	}, nil
}

// redisClient connects to the Redis of an environment variable (default def).
func redisClient(ctx context.Context, name, def string, naive bool, log *slog.Logger) (*redis.Client, error) {
	opts, err := redis.ParseURL(env(name, def))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if !naive {
		// Deadlines come from the request budget; a retry inside a 5 ms budget is pointless.
		opts.ContextTimeoutEnabled = true
		opts.MaxRetries = -1
		opts.DialTimeout = 100 * time.Millisecond
		opts.PoolTimeout = 50 * time.Millisecond
		opts.MinIdleConns = 8
	}
	c := redis.NewClient(opts)
	if err := c.Ping(ctx).Err(); err != nil {
		log.Warn("redis unreachable; requests degrade until it is back", "env", name, "err", err)
	}
	return c, nil
}

// checkRedis warns about a setup that would lose state silently or fill it: the state instance
// evicting keys, the cache instance not evicting, or both URLs on one instance (same run_id). A
// Redis that is down, or refuses INFO / CONFIG, is not checked.
func checkRedis(ctx context.Context, state, cache *redis.Client, log *slog.Logger) {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	runID := func(c *redis.Client) string {
		raw, err := c.Info(ctx, "server").Result()
		if err != nil {
			return ""
		}
		for _, line := range strings.Split(raw, "\n") {
			if v, ok := strings.CutPrefix(strings.TrimSpace(line), "run_id:"); ok {
				return v
			}
		}
		return ""
	}
	policy := func(c *redis.Client) string {
		v, err := c.ConfigGet(ctx, "maxmemory-policy").Result()
		if err != nil {
			return ""
		}
		return v["maxmemory-policy"]
	}
	if id := runID(state); id != "" && id == runID(cache) {
		log.Warn("REDIS_URL and CACHE_REDIS_URL are the same Redis: result pages and candidates fill the state instance")
	}
	if p := policy(state); p != "" && p != "noeviction" {
		log.Warn("the state Redis evicts keys: dedup markers, frequency caps and spend counters can disappear", "maxmemory-policy", p)
	}
	if p := policy(cache); p == "noeviction" {
		log.Warn("the cache Redis does not evict: once it is full, pages and the candidate cache fail", "maxmemory-policy", p)
	}
}

// spanName keeps span names to the route, not the concrete path.
func spanName(_ string, r *http.Request) string {
	p := r.URL.Path
	switch {
	case strings.HasPrefix(p, "/v1/items/"):
		p = "/v1/items/{id}"
	case strings.HasPrefix(p, "/v1/users/"):
		p = "/v1/users/{id}/context"
	}
	return r.Method + " " + p
}

func run(log *slog.Logger) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	shutdownTracing, tracingOn, err := tracing.Setup(ctx, "recloop-api")
	if err != nil {
		return err
	}
	defer func() {
		sctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = shutdownTracing(sctx)
	}()

	naive := env("RECLOOP_RESILIENCE", "full") == "naive"
	b, err := bundle.Load(env("RECLOOP_BUNDLE", "artifacts/bundles/current"))
	if err != nil {
		return err
	}
	log.Info("bundle loaded", "version", b.Version, "dir", b.Dir, "items", b.NumItems)

	st, err := store.Open(ctx, env("DATABASE_URL", "postgres://recloop:recloop@localhost:15432/recloop?sslmode=disable"))
	if err != nil {
		return err
	}
	defer st.Close()
	cat, err := catalog.Load(ctx, st, log)
	if err != nil {
		return err
	}
	if cat.Len() != b.NumItems {
		return errors.New("catalog and bundle disagree on the number of items: run `make ingest`")
	}
	// Bundle versions (design §6): model_versions says which one is active; without one, the
	// startup bundle becomes it (M1's behaviour).
	bundles := bundle.NewRegistry(env("RECLOOP_BUNDLES_DIR", filepath.Dir(b.Dir)), b)
	check := func(nb *bundle.Bundle) error {
		if nb.NumItems != cat.Len() {
			return fmt.Errorf("bundle %s has %d items, the catalog %d", nb.Version, nb.NumItems, cat.Len())
		}
		return recall.CheckItemCFGolden(nb)
	}
	active, err := st.ActiveModel(ctx)
	switch {
	case err != nil:
		return err
	case active == "":
		if err := st.RegisterActiveModel(ctx, b.Version, b.Dir, b.Manifest); err != nil {
			return err
		}
	case active != b.Version:
		ab, err := bundles.Ensure(active)
		if err == nil {
			err = check(ab)
		}
		if err != nil {
			return fmt.Errorf("model_versions says %s is active, but it does not load: %w", active, err)
		}
		if err := bundles.SetActive(active); err != nil {
			return err
		}
		log.Info("active bundle from model_versions", "version", active)
	}

	// Two Redis instances (design §19, 2026-11-08): state and cache.
	rdb, err := redisClient(ctx, "REDIS_URL", "redis://localhost:16390/0", naive, log)
	if err != nil {
		return err
	}
	defer rdb.Close()
	cacheRdb, err := redisClient(ctx, "CACHE_REDIS_URL", "redis://localhost:16391/0", naive, log)
	if err != nil {
		return err
	}
	defer cacheRdb.Close()
	checkRedis(ctx, rdb, cacheRdb, log)

	gopts := []grpc.DialOption{grpc.WithTransportCredentials(insecure.NewCredentials())}
	if tracingOn {
		gopts = append(gopts, grpc.WithStatsHandler(otelgrpc.NewClientHandler()))
	}
	conn, err := grpc.NewClient(env("MODEL_SERVER_ADDR", "127.0.0.1:18081"), gopts...)
	if err != nil {
		return err
	}
	defer conn.Close()
	ms := pb.NewModelServerClient(conn)
	health := healthpb.NewHealthClient(conn)

	// A config naming a ranker the api does not know is refused (design §24.4): at startup the
	// api does not start, later the previous config stays.
	exps := experiment.NewLoader(func(ctx context.Context) ([]experiment.Experiment, error) {
		es, err := st.RunningExperiments(ctx)
		if err == nil {
			err = api.CheckExperiments(es)
		}
		return es, err
	}, log)
	if err := exps.Refresh(ctx); err != nil {
		return err
	}
	defaultRanker := env("RANKER", ranking.RRF)
	if !ranking.Known(defaultRanker) {
		return fmt.Errorf("RANKER=%q: one of %s", defaultRanker, strings.Join(ranking.Names, ", "))
	}

	bg, cancelBG := context.WithCancel(context.Background())
	defer cancelBG()
	users := userstate.Store{R: rdb}

	// Event log: Redpanda (default) or the synchronous M1 path.
	var (
		publisher  events.Publisher
		servedSink events.ServedSink
		kafka      *kgo.Client
	)
	switch mode := env("EVENTS_MODE", "redpanda"); mode {
	case "redpanda":
		kafka, err = kgo.NewClient(
			kgo.SeedBrokers(strings.Split(env("KAFKA_BROKERS", "localhost:19092"), ",")...),
			kgo.ClientID("recloop-api"),
			kgo.DefaultProduceTopic(events.Topic),
			// POST /v1/events waits for the acknowledgement: send at once instead of lingering
			// for a fuller batch (concurrent requests still share produce requests).
			kgo.ProducerLinger(0),
			kgo.RecordDeliveryTimeout(30*time.Second),
		)
		if err != nil {
			return err
		}
		defer kafka.Close()
		k := events.Kafka{Client: kafka, Topic: events.Topic}
		publisher, servedSink = k, k
	case "direct":
		direct := &events.Direct{DB: st, State: users, OnStock: cat.SetStock, Now: time.Now}
		if keys, err := adtoken.KeysFromEnv(); err == nil {
			direct.FreqKey = aggregator.FreqKeys(keys) // the aggregator's frequency-cap rule
		}
		publisher = direct
		servedSink = events.PGServed{DB: st}
	default:
		return errors.New("EVENTS_MODE must be redpanda or direct, not " + mode)
	}
	served := events.NewServedWriter(servedSink, 8192, log)
	go served.Run(bg, 200, 100*time.Millisecond)
	// Stock changes arrive asynchronously (purchase -> log-sink -> trigger): poll it often.
	go cat.Run(bg, 5*time.Second, 10*time.Minute)
	go exps.Run(bg, 10*time.Second)
	go st.MaintainPartitions(bg, 10*time.Minute, func(err error) { log.Warn("events_raw partitions", "err", err) })

	breakerChange := func(name string, from, to resilience.State) {
		metrics.BreakerState.WithLabelValues(name).Set(float64(to))
		metrics.BreakerTransitions.WithLabelValues(name, to.String()).Inc()
		log.Warn("circuit breaker", "dependency", name, "from", from.String(), "to", to.String())
	}
	// Breakers guard the calls whose failure is slow: the model server (up to 35 ms of the
	// budget per call) and the text search in PostgreSQL. Redis gets none: its calls are capped
	// at 3-10 ms by their stage budgets and fail at once when Redis is down, so a breaker would
	// save little and could open on a short burst of slow calls (seen on a cold start through
	// Docker Desktop's port forwarder: 10 s without user state for a few late replies).
	breakerCfg, err := resilience.ParseWindow(env("BREAKER_WINDOW", resilience.DefaultBreaker.String()))
	if err != nil {
		return err
	}
	var msBreaker, pgBreaker, rankBreaker *resilience.Breaker
	if !naive {
		msBreaker = resilience.NewBreaker("model_server", breakerCfg, breakerChange)
		pgBreaker = resilience.NewBreaker("postgres", breakerCfg, breakerChange)
		// Rank gets a breaker of its own: a slow Rank must not cut Retrieve (SASRec recall).
		rankBreaker = resilience.NewBreaker("rank", breakerCfg, breakerChange)
		for _, name := range []string{"model_server", "postgres", "rank"} {
			metrics.BreakerState.WithLabelValues(name).Set(0)
		}
	}
	var rankClient *ranking.Client
	if env("RANK", "on") != "off" {
		fixed, err := envFloat("ADS_FIXED_PCTR", 0.01)
		if err != nil {
			return err
		}
		rankClient = &ranking.Client{MS: ms, Breaker: rankBreaker, Fixed: ads.FixedPCTR(fixed)}
	}
	msAdmin := release.HTTPModelServer{Base: env("MODEL_SERVER_ADMIN_URL", "http://127.0.0.1:18082")}
	releases := &release.Controller{Store: st, Bundles: bundles, MS: msAdmin, Check: check, Log: log, Now: time.Now}
	go releases.Run(bg, 2*time.Second)
	var cands *cache.CandidateCache
	if env("CANDIDATE_CACHE", "on") != "off" {
		cands = &cache.CandidateCache{R: cacheRdb, TTL: cache.CandidateTTL}
	}
	adSrv, err := adServer(ctx, bg, st, log)
	if err != nil {
		return err
	}
	if adSrv != nil {
		// While the state Redis is full, frequency caps and spend stop counting: no ads.
		full := &userstate.Fullness{R: rdb, Log: log}
		go full.Run(bg, ads.RefreshEvery)
		adSrv.State = full
		// The pCTR's recent item CTR: a table of the aggregator's buckets, rebuilt in the
		// background after every 5-minute boundary (never on the request path).
		ctr := &itemctr.Refresher{R: rdb, Log: log, Now: time.Now}
		if _, err := ctr.Refresh(ctx); err != nil {
			log.Warn("item CTR table not built yet; the pCTR uses its prior until it is", "err", err)
		}
		go ctr.Run(bg)
		adSrv.ItemCTR = ctr
	}

	srv := &api.Server{
		Catalog:       cat,
		Bundle:        b,
		Bundles:       bundles,
		Rank:          rankClient,
		DefaultRanker: defaultRanker,
		Release:       releases,
		Users:         users,
		Pages:         cache.Pages{R: cacheRdb},
		Cands:         cands,
		Exps:          exps,
		Events:        publisher,
		Served:        served,
		Redis:         rdb,
		Sources: map[string][]mixer.Spec{
			recall.SurfaceHome: {
				{Source: recall.SASRec{Client: ms}, Timeout: envMillis("SASREC_TIMEOUT_MS", 35), MinTimeout: 5 * time.Millisecond, K: 200, Breaker: msBreaker},
				{Source: recall.ItemCF{B: b}, Timeout: 10 * time.Millisecond, K: 200},
				{Source: recall.Pop{B: b}, Timeout: 10 * time.Millisecond, K: 200},
				// M7: nearline MiniOneRec results, read with the user context; only arms whose
				// recall params give "gen" a weight and a "gen_version" read them (design §11).
				{Source: recall.Gen{}, Timeout: 10 * time.Millisecond, K: 50},
			},
			recall.SurfaceItem: {
				{Source: recall.ItemCF{B: b}, Timeout: 10 * time.Millisecond, K: 100},
				{Source: recall.Text{S: st, Version: TextModel}, Timeout: envMillis("TEXT_TIMEOUT_MS", 35), MinTimeout: 5 * time.Millisecond, K: 50, Breaker: pgBreaker},
			},
			// The shopping assistant's signal: the home sources over history + seed items.
			recall.SurfaceChat: {
				{Source: recall.SASRec{Client: ms}, Timeout: envMillis("SASREC_TIMEOUT_MS", 35), MinTimeout: 5 * time.Millisecond, K: 200, Breaker: msBreaker},
				{Source: recall.ItemCF{B: b}, Timeout: 10 * time.Millisecond, K: 200},
				{Source: recall.Pop{B: b}, Timeout: 10 * time.Millisecond, K: 200},
			},
		},
		Weights: map[string]map[string]float64{
			recall.SurfaceHome: {"sasrec": 1.0, "itemcf": 1.0, "pop": 0.3, "gen": 0},
			recall.SurfaceItem: {"itemcf": 1.0, "text": 1.0},
			recall.SurfaceChat: {"sasrec": 1.0, "itemcf": 1.0, "pop": 0.3},
		},
		Plan:      plan(),
		Naive:     naive,
		AccessLog: env("ACCESS_LOG", "1") != "0",
		Ready: func(ctx context.Context) map[string]string {
			ctx, cancel := context.WithTimeout(ctx, time.Second)
			defer cancel()
			out := map[string]string{"postgres": "ok", "redis": "ok", "redis_cache": "ok", "model_server": "ok"}
			if err := st.Pool.Ping(ctx); err != nil {
				out["postgres"] = err.Error()
			}
			if err := rdb.Ping(ctx).Err(); err != nil {
				out["redis"] = err.Error()
			}
			if err := cacheRdb.Ping(ctx).Err(); err != nil {
				out["redis_cache"] = err.Error()
			}
			if r, err := health.Check(ctx, &healthpb.HealthCheckRequest{}); err != nil {
				out["model_server"] = err.Error()
			} else if r.Status != healthpb.HealthCheckResponse_SERVING {
				out["model_server"] = r.Status.String()
			}
			if kafka != nil {
				out["redpanda"] = "ok"
				if err := kafka.Ping(ctx); err != nil {
					out["redpanda"] = err.Error()
				}
			}
			return out
		},
		Log: log,
		Now: time.Now,

		Campaigns: st,    // the advertiser api (design §9.5)
		Ads:       adSrv, // sponsored slots (design §9.2)
	}

	handler := srv.Handler()
	if tracingOn {
		handler = otelhttp.NewHandler(handler, "api", otelhttp.WithSpanNameFormatter(spanName),
			otelhttp.WithFilter(func(r *http.Request) bool {
				switch r.URL.Path {
				case "/metrics", "/healthz", "/readyz": // scrapes and probes, not traffic
					return false
				}
				return true
			}))
	}
	addr := env("API_ADDR", "127.0.0.1:18080")
	httpSrv := &http.Server{Addr: addr, Handler: handler, ReadHeaderTimeout: 5 * time.Second, IdleTimeout: 2 * time.Minute}
	errc := make(chan error, 1)
	go func() { errc <- httpSrv.ListenAndServe() }()
	log.Info("api listening", "addr", addr, "bundle", bundles.Active().Version, "config_version", exps.Current().Version,
		"events", env("EVENTS_MODE", "redpanda"), "naive", naive, "candidate_cache", cands != nil, "tracing", tracingOn,
		"budget_ms", srv.Plan.Total.Milliseconds(), "breaker_window", breakerCfg.String(), "ads", adSrv != nil)

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}
	log.Info("shutting down")
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	err = httpSrv.Shutdown(shutdownCtx)
	cancelBG()
	served.Wait()
	written, dropped := served.Stats()
	log.Info("served events", "written", written, "dropped", dropped)
	return err
}
