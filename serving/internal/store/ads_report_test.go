package store

import "testing"

func TestReportPredictedCTR(t *testing.T) {
	rep := Report{Days: []ReportDay{
		{Impressions: 3, Clicks: 1, predictions: 3, predictionSum: 90000},
		{Impressions: 1, predictions: 1, predictionSum: 10000, PCTRFixed: true},
		{Impressions: 6}, // old slots without scores
		{},
	}}
	rep.summarize()
	if got := rep.Total.PredCTR; got == nil || *got != 0.025 || !rep.Total.PCTRFixed {
		t.Fatalf("want a 2.5%% mean including the fixed estimate, got %+v", rep.Total)
	}
	if got := rep.Total.CTR; got == nil || *got != 0.1 {
		t.Fatalf("actual CTR must use all ten impressions: %+v", rep.Total)
	}
	first := rep.Days[0]
	if first.PredCTR == nil || *first.PredCTR != 0.03 || first.PCTRFixed {
		t.Fatalf("model-only day: %+v", first)
	}
	if rep.Days[2].PredCTR != nil || rep.Days[3].PredCTR != nil || rep.Days[3].CTR != nil {
		t.Fatal("unavailable rates must stay null")
	}
}

func TestReportZeroPrediction(t *testing.T) {
	rep := Report{Days: []ReportDay{{Impressions: 1, predictions: 1}}}
	rep.summarize()
	if got := rep.Total.PredCTR; got == nil || *got != 0 || rep.Total.PCTRFixed {
		t.Fatalf("zero prediction: %+v", rep.Total)
	}
}
