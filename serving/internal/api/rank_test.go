package api_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/redis/go-redis/v9"
	"google.golang.org/grpc"

	pb "github.com/heyemlee/recloop/serving/gen/recloop/modelserver/v1"
	"github.com/heyemlee/recloop/serving/internal/api"
	"github.com/heyemlee/recloop/serving/internal/bundle"
	"github.com/heyemlee/recloop/serving/internal/events"
	"github.com/heyemlee/recloop/serving/internal/experiment"
	"github.com/heyemlee/recloop/serving/internal/ranking"
)

// rankMS stands in for the model server's Rank: score = item id (so LightGBM's order is the
// item ids, highest first), or an error, or a delay longer than the ranking budget. With deep,
// it also answers as a bundle with the deep ranker: score = -item id (lowest id first).
type rankMS struct {
	pb.ModelServerClient
	fail  bool
	delay time.Duration
	deep  bool
	mu    sync.Mutex
	calls int
}

func (f *rankMS) Rank(ctx context.Context, in *pb.RankRequest, _ ...grpc.CallOption) (*pb.RankResponse, error) {
	f.mu.Lock()
	f.calls++
	f.mu.Unlock()
	if f.fail {
		return nil, errors.New("unavailable")
	}
	select {
	case <-time.After(f.delay):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	resp := &pb.RankResponse{ModelVersion: "test-bundle-v1", FeatureNames: []string{"sasrec_score", "n_sources"}, Ranker: "lightgbm"}
	deep := &pb.TargetScores{Target: "next"}
	for _, c := range in.Candidates {
		resp.Features = append(resp.Features, 0.5, float32(len(c.Hits)))
		resp.Scores = append(resp.Scores, float32(c.ItemId))
		deep.Scores = append(deep.Scores, -float32(c.ItemId))
	}
	if f.deep {
		resp.DeepRanker, resp.DeepScores = "deep", []*pb.TargetScores{deep}
	}
	return resp, nil
}

type captureSink struct {
	mu  sync.Mutex
	evs []events.Event
}

func (c *captureSink) WriteServed(_ context.Context, evs []events.Event) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.evs = append(c.evs, evs...)
	return nil
}

func itemIDs(r memResp) []int32 {
	out := make([]int32, len(r.items))
	for i, it := range r.items {
		out[i] = it.ItemID
	}
	return out
}

func TestRankStageOrdersByLightGBMAndFallsBackToRRF(t *testing.T) {
	_, rdb := miniRedis(t)
	seed := func(user string) {
		for i, it := range []string{"3", "4", "5"} {
			rdb.ZAdd(context.Background(), "u:"+user+":hist", redis.Z{Score: float64(i + 1), Member: it})
		}
	}
	// Same history for every user; one user per case, so no case reads another's cached list.
	for _, u := range []string{"7", "8", "9", "10", "12"} {
		seed(u)
	}

	// RRF only (no Rank client): the baseline order.
	base := memServer(t, rdb, &fakeModel{delay: time.Millisecond}, false)
	rrf := call(t, base, "7")

	newServer := func(ms *rankMS, ranker string) (*api.Server, *rankMS) {
		s := memServer(t, rdb, &fakeModel{delay: time.Millisecond}, false)
		s.Bundle.Ranking = &bundle.Ranking{Features: []string{"sasrec_score", "n_sources"}, Ranker: "lightgbm"}
		s.Rank = &ranking.Client{MS: ms, Fixed: 0.01}
		s.DefaultRanker = ranker
		return s, ms
	}

	lgbm, ms := newServer(&rankMS{}, ranking.LightGBM)
	got := call(t, lgbm, "8")
	if got.code != 200 || len(got.degraded) != 0 || ms.calls != 1 {
		t.Fatalf("lightgbm: %d %v (%d Rank calls)", got.code, got.degraded, ms.calls)
	}
	if slices.Equal(itemIDs(got), itemIDs(rrf)) || got.items[0].ItemID < got.items[1].ItemID {
		t.Fatalf("not LightGBM's order: %v (RRF %v)", itemIDs(got), itemIDs(rrf))
	}

	// The RRF arm makes the same call (features for the served log) and keeps RRF's order.
	same, ms2 := newServer(&rankMS{}, ranking.RRF)
	if r := call(t, same, "9"); !slices.Equal(itemIDs(r), itemIDs(rrf)) || ms2.calls != 1 || len(r.degraded) != 0 {
		t.Fatalf("rrf arm: %v vs %v, %d calls, %v", itemIDs(r), itemIDs(rrf), ms2.calls, r.degraded)
	}

	// A failed or slow Rank call: RRF's order, the degradation recorded.
	for _, tc := range []struct {
		ms   *rankMS
		want string
		user string
	}{{&rankMS{fail: true}, "rank_error", "10"}, {&rankMS{delay: 200 * time.Millisecond}, "rank_timeout", "12"}} {
		srv, _ := newServer(tc.ms, ranking.LightGBM)
		r := call(t, srv, tc.user)
		if r.code != 200 || !slices.Contains(r.degraded, tc.want) || !slices.Equal(itemIDs(r), itemIDs(rrf)) {
			t.Fatalf("%s: %d %v %v", tc.want, r.code, r.degraded, itemIDs(r))
		}
		if r.took > 150*time.Millisecond {
			t.Fatalf("%s took %v: the ranking budget must cap it", tc.want, r.took)
		}
	}
}

// servedOf answers one home request of user (history 3, 4, 5) and returns its served event's
// payload.
func servedOf(t *testing.T, s *api.Server, rdb redis.UniversalClient, user string) []byte {
	t.Helper()
	for i, it := range []string{"3", "4", "5"} {
		rdb.ZAdd(context.Background(), "u:"+user+":hist", redis.Z{Score: float64(i + 1), Member: it})
	}
	sink := &captureSink{}
	ctx, cancel := context.WithCancel(context.Background())
	s.Served = events.NewServedWriter(sink, 64, s.Log)
	go s.Served.Run(ctx, 10, time.Millisecond)
	defer func() { cancel(); s.Served.Wait() }()
	if r := call(t, s, user); r.code != 200 || len(r.degraded) != 0 {
		t.Fatal(r.code, r.degraded)
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		sink.mu.Lock()
		n := len(sink.evs)
		sink.mu.Unlock()
		if n > 0 || time.Now().After(deadline) {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	sink.mu.Lock()
	defer sink.mu.Unlock()
	if len(sink.evs) == 0 {
		t.Fatal("no served event")
	}
	return sink.evs[0].Payload
}

func TestServedEventLogsTheFeaturesAndTheRanker(t *testing.T) {
	_, rdb := miniRedis(t)
	s := memServer(t, rdb, &fakeModel{delay: time.Millisecond}, false)
	s.Bundle.Ranking = &bundle.Ranking{Features: []string{"sasrec_score", "n_sources"}, Ranker: "lightgbm"}
	s.Rank = &ranking.Client{MS: &rankMS{}, Fixed: 0.01}
	s.DefaultRanker = ranking.LightGBM
	payload := servedOf(t, s, rdb, "11")
	var p struct {
		Ranker   string   `json:"ranker"`
		Features []string `json:"features"`
		Items    []struct {
			F    []*float64 `json:"f"`
			LGBM *float64   `json:"lgbm"`
		} `json:"items"`
	}
	if err := json.Unmarshal(payload, &p); err != nil {
		t.Fatal(err)
	}
	if p.Ranker != "lightgbm" || len(p.Features) != 2 || len(p.Items) == 0 {
		t.Fatalf("payload %s", payload)
	}
	for i, it := range p.Items {
		if len(it.F) != 2 || it.F[0] == nil || *it.F[0] != 0.5 || it.LGBM == nil {
			t.Fatalf("item %d: %s", i, payload)
		}
	}
}

func TestDeepRankerOrdersTheListAndIsLogged(t *testing.T) {
	_, rdb := miniRedis(t)
	s := memServer(t, rdb, &fakeModel{delay: time.Millisecond}, false)
	s.Bundle.Ranking = &bundle.Ranking{Features: []string{"sasrec_score", "n_sources"}, Ranker: "lightgbm", Deep: "deep"}
	s.Rank = &ranking.Client{MS: &rankMS{deep: true}, Fixed: 0.01}
	s.DefaultRanker = ranking.Deep
	payload := servedOf(t, s, rdb, "13")
	var p struct {
		Ranker     string `json:"ranker"`
		DeepTarget string `json:"deep_target"`
		Items      []struct {
			ItemID int32    `json:"item_id"`
			Score  float64  `json:"score"`
			LGBM   *float64 `json:"lgbm"`
			Deep   *float64 `json:"deep"`
		} `json:"items"`
	}
	if err := json.Unmarshal(payload, &p); err != nil {
		t.Fatal(err)
	}
	if p.Ranker != "deep" || p.DeepTarget != "next" || len(p.Items) < 2 {
		t.Fatalf("payload %s", payload)
	}
	for i, it := range p.Items {
		if it.Deep == nil || *it.Deep != -float64(it.ItemID) || it.LGBM == nil || it.Score != *it.Deep {
			t.Fatalf("item %d: %s", i, payload)
		}
		if i > 0 && it.ItemID < p.Items[i-1].ItemID {
			t.Fatalf("not the deep ranker's order (lowest id first): %s", payload)
		}
	}
	// A cached list keeps the ranker that ordered it.
	if r := call(t, s, "13"); r.cache != "hit" || itemIDs(r)[0] != p.Items[0].ItemID {
		t.Fatalf("cache %q: %v", r.cache, itemIDs(r))
	}
}

func TestUnknownRankersAreRefused(t *testing.T) {
	exp := func(layer, params string) experiment.Experiment {
		return experiment.Experiment{ID: "x", Layer: layer, Variants: []experiment.Variant{{Name: "a", Share: 100, Params: json.RawMessage(params)}}}
	}
	for _, tc := range []struct {
		e  experiment.Experiment
		ok bool
	}{
		{exp("rank", `{"ranker": "deep"}`), true},
		{exp("rank", `{"ranker": "lightgbm", "pin_version": "v"}`), true},
		{exp("rank", `{"pin_version": "v"}`), true}, // the canary: the default ranker
		{exp("rank", `{"ranker": "lgbm"}`), false},
		{exp("rank", `{"ranker": "DEEP"}`), false},
		{exp("recall", `{"ranker": "lgbm"}`), true}, // only the rank layer reads it
	} {
		if err := api.CheckExperiments([]experiment.Experiment{tc.e}); (err == nil) != tc.ok {
			t.Errorf("%s %s: %v", tc.e.Layer, tc.e.Variants[0].Params, err)
		}
	}
	// The admin api answers 400 before anything is stored (a stored one would panic here).
	_, rdb := miniRedis(t)
	s := memServer(t, rdb, &fakeModel{}, false)
	s.Release = struct{ api.Releaser }{}
	body := `{"layer": "rank", "bucket_from": 0, "bucket_to": 100, "variants": [{"name": "a", "share": 100, "params": {"ranker": "lgbm"}}]}`
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPut, "/internal/admin/experiments/x", strings.NewReader(body)))
	if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), "unknown ranker") {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}
