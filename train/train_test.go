package train

import (
	"strings"
	"testing"

	nn "github.com/rchen-dev/lightweight-nn"
)

// stub is a game that is over immediately; enough to check argument validation.
type stub struct{ in, act int }

func (s stub) InputSize() int { return s.in }
func (s stub) Actions() int   { return s.act }
func (s stub) Start() State   { return stubState{} }

type stubState struct{}

func (stubState) Player() int        { return 0 }
func (stubState) Encode([]float32)   {}
func (stubState) Legal(m []bool)     {}
func (stubState) Play(int) State     { return stubState{} }
func (stubState) Over() bool         { return true }
func (stubState) Reward(int) float32 { return 0 }

type badSym struct{ stub }

func (badSym) Symmetries() [][]int { return [][]int{{0, 1}} }

func TestTrainValidatesArguments(t *testing.T) {
	cfg := DefaultConfig()
	if err := Train(stub{2, 2}, nn.New(1, 3, 2), cfg); err == nil || !strings.Contains(err.Error(), "inputs") {
		t.Fatalf("expected a shape error, got %v", err)
	}
	cfg.Gamma = 0
	if err := Train(stub{2, 2}, nn.New(1, 2, 2), cfg); err == nil {
		t.Fatal("expected a gamma error")
	}
	cfg = DefaultConfig()
	if err := Train(badSym{stub{2, 3}}, nn.New(1, 2, 3), cfg); err == nil {
		t.Fatal("expected an error for symmetries on a game with InputSize != Actions")
	}
	cfg.Games = 5
	if err := Train(stub{2, 2}, nn.New(1, 2, 2), cfg); err != nil {
		t.Fatal(err)
	}
}
