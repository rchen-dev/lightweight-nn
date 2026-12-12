// Package train is an optional helper on top of package nn. It trains a policy
// net for turn-based, two-player, zero-sum games described by the Game
// interface. Package nn does not depend on it; use nn directly if you prefer.
package train

import (
	"math/rand"

	nn "github.com/rchen-dev/lightweight-nn"
)

// State is one position. Implementations should treat it as immutable:
// Play returns a new State.
type State interface {
	Player() int // side to move: 0 (moves first) or 1
	// Encode writes the position from the mover's point of view
	// (for example +1 own piece, -1 opponent piece) into in, len Game.InputSize().
	Encode(in []float32)
	// Legal sets mask[a] for every action a, len Game.Actions().
	Legal(mask []bool)
	Play(action int) State
	Over() bool
	// Reward is +1 for a win, 0 for a draw and -1 for a loss for player. Valid when Over.
	Reward(player int) float32
}

// Game describes a game to the trainer.
type Game interface {
	InputSize() int
	Actions() int
	Start() State
}

// Symmetric is an optional Game extension. Each permutation maps a cell index i
// to Perm[i] and must leave the game's rules unchanged (for a board: rotations
// and mirrors). It requires InputSize() == Actions() with input i and action i
// referring to the same cell. Training then also learns from the rotated and
// mirrored versions of every position.
type Symmetric interface {
	Symmetries() [][]int
}

// Policy picks a legal action. Policies hold scratch buffers, so do not share
// one between goroutines.
type Policy func(State, *rand.Rand) int

// Random plays a uniformly random legal action.
func Random(g Game) Policy {
	mask := make([]bool, g.Actions())
	return func(s State, r *rand.Rand) int {
		s.Legal(mask)
		n := 0
		for _, ok := range mask {
			if ok {
				n++
			}
		}
		k := r.Intn(n)
		for a, ok := range mask {
			if ok {
				if k == 0 {
					return a
				}
				k--
			}
		}
		return 0
	}
}

// Greedy plays the net's highest-scoring legal action.
func Greedy(g Game, net *nn.Net) Policy {
	in, mask := make([]float32, g.InputSize()), make([]bool, g.Actions())
	return func(s State, _ *rand.Rand) int {
		s.Encode(in)
		s.Legal(mask)
		best, bv := -1, float32(0)
		for a, v := range net.Forward(in) {
			if mask[a] && (best < 0 || v > bv) {
				best, bv = a, v
			}
		}
		return best
	}
}

// Sampled plays an action drawn from the net's softmax over legal actions.
func Sampled(g Game, net *nn.Net) Policy {
	in, mask, p := make([]float32, g.InputSize()), make([]bool, g.Actions()), make([]float32, g.Actions())
	return func(s State, r *rand.Rand) int {
		s.Encode(in)
		s.Legal(mask)
		nn.Softmax(net.Forward(in), mask, p)
		return nn.Sample(p, r)
	}
}

// Score counts results from one side's point of view.
type Score struct{ Win, Draw, Loss int }

// Report is the result of Evaluate: the policy's record when moving first and second.
type Report struct{ First, Second Score }

// Evaluate plays games between p and opp, alternating who moves first.
func Evaluate(g Game, p, opp Policy, games int, seed int64) Report {
	r := rand.New(rand.NewSource(seed))
	var rep Report
	for i := 0; i < games; i++ {
		me := i % 2 // the side p plays
		s := g.Start()
		for !s.Over() {
			if s.Player() == me {
				s = s.Play(p(s, r))
			} else {
				s = s.Play(opp(s, r))
			}
		}
		sc := &rep.First
		if me == 1 {
			sc = &rep.Second
		}
		switch w := s.Reward(me); {
		case w > 0:
			sc.Win++
		case w < 0:
			sc.Loss++
		default:
			sc.Draw++
		}
	}
	return rep
}
