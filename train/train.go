package train

import (
	"fmt"
	"math"
	"math/rand"

	nn "github.com/rchen-dev/lightweight-nn"
)

// Config controls Train. Start from DefaultConfig and change what you need.
type Config struct {
	Games int     // self-play games
	LR    float32 // policy-gradient step size
	Gamma float32 // reward discount toward early moves, 0 < Gamma <= 1
	Seed  int64

	// Each game is played against a random opponent with probability RandomFrac,
	// against an older snapshot of the net with probability PoolFrac, and as
	// two-sided self-play otherwise. Only the net's own moves are learned from.
	RandomFrac float64
	PoolFrac   float64
	PoolEvery  int // add a snapshot every PoolEvery games (0 disables the pool)
	PoolSize   int // keep the newest PoolSize snapshots

	Baseline bool // subtract a running average reward to cut variance

	// Teacher, when set, gives ImitateGames games of supervised warm-up: the net
	// learns to copy Teacher on positions reached by teacher play mixed with
	// ImitateExplore random moves. Do this before self-play to start from a strong policy.
	Teacher        Policy
	ImitateGames   int
	ImitateLR      float32
	ImitateExplore float64

	Progress      func(game int) // optional, called every ProgressEvery games
	ProgressEvery int
}

// DefaultConfig returns settings that worked well on tic-tac-toe (about 98%
// wins as first player and 81% as second against a random opponent).
func DefaultConfig() Config {
	return Config{
		Games: 100000, LR: 0.005, Gamma: 0.9, Seed: 1,
		RandomFrac: 0.5, PoolFrac: 0.25, PoolEvery: 5000, PoolSize: 8,
		ImitateLR: 0.02, ImitateExplore: 0.3,
	}
}

type step struct {
	in     []float32
	mask   []bool
	action int
	player int
}

// Train improves net in place. The net must have g.InputSize() inputs and
// g.Actions() outputs.
func Train(g Game, net *nn.Net, cfg Config) error {
	if net.Sizes[0] != g.InputSize() || net.Sizes[len(net.Sizes)-1] != g.Actions() {
		return fmt.Errorf("train: net is %v but the game needs %d inputs and %d outputs",
			net.Sizes, g.InputSize(), g.Actions())
	}
	if cfg.Gamma <= 0 || cfg.Gamma > 1 {
		return fmt.Errorf("train: Gamma must be in (0, 1]")
	}
	t := &trainer{g: g, net: net, cfg: cfg, r: rand.New(rand.NewSource(cfg.Seed)),
		probs: make([]float32, g.Actions()), grad: make([]float32, g.Actions())}
	if sym, ok := g.(Symmetric); ok {
		t.perms = sym.Symmetries()
		if g.InputSize() != g.Actions() {
			return fmt.Errorf("train: Symmetric games need InputSize == Actions")
		}
	}
	if cfg.Teacher != nil && cfg.ImitateGames > 0 {
		t.imitate()
	}
	t.selfPlay()
	return nil
}

type trainer struct {
	g     Game
	net   *nn.Net
	cfg   Config
	r     *rand.Rand
	perms [][]int
	probs []float32
	grad  []float32
	base  float32
}

func (t *trainer) record(s State, action int) step {
	st := step{in: make([]float32, t.g.InputSize()), mask: make([]bool, t.g.Actions()), action: action, player: s.Player()}
	s.Encode(st.in)
	s.Legal(st.mask)
	return st
}

// view is a position seen through one symmetry (nil = unchanged).
func (t *trainer) pick() []int {
	if len(t.perms) == 0 {
		return nil
	}
	return t.perms[t.r.Intn(len(t.perms))]
}

// learn applies one gradient step: scale*(softmax - onehot(action)).
func (t *trainer) learn(st step, scale, lr float32) {
	nn.Softmax(t.net.Forward(st.in), st.mask, t.probs)
	for i := range t.grad {
		t.grad[i] = scale * t.probs[i]
	}
	t.grad[st.action] -= scale
	t.net.Backward(t.grad, lr)
}

// permute returns the step as seen through p, which sends cell i to p[i].
func permute(st step, p []int) step {
	if p == nil {
		return st
	}
	out := step{in: make([]float32, len(st.in)), mask: make([]bool, len(st.mask)), action: p[st.action], player: st.player}
	for i := range st.in {
		out.in[p[i]], out.mask[p[i]] = st.in[i], st.mask[i]
	}
	return out
}

func (t *trainer) imitate() {
	explore := Random(t.g)
	for i := 0; i < t.cfg.ImitateGames; i++ {
		s := t.g.Start()
		for !s.Over() {
			want := t.cfg.Teacher(s, t.r)
			// Supervised learning can use any symmetric copy of the position.
			t.learn(permute(t.record(s, want), t.pick()), 1, t.cfg.ImitateLR)
			if t.r.Float64() < t.cfg.ImitateExplore {
				want = explore(s, t.r)
			}
			s = s.Play(want)
		}
	}
}

// act samples a move from the net as seen through a random symmetry. The step
// is recorded in that same view, so the policy gradient stays on-policy.
func (t *trainer) act(s State) (int, step) {
	p := t.pick()
	st := permute(t.record(s, 0), p)
	nn.Softmax(t.net.Forward(st.in), st.mask, t.probs)
	st.action = nn.Sample(t.probs, t.r)
	a := st.action
	for i := range p { // map back to the real board
		if p[i] == st.action {
			a = i
			break
		}
	}
	return a, st
}

func (t *trainer) selfPlay() {
	cfg := t.cfg
	random := Random(t.g)
	var pool []Policy
	var snaps []*nn.Net
	for game := 1; game <= cfg.Games; game++ {
		var opp Policy // nil: two-sided self-play
		oppSide := -1
		switch x := t.r.Float64(); {
		case x < cfg.RandomFrac:
			opp, oppSide = random, t.r.Intn(2)
		case x < cfg.RandomFrac+cfg.PoolFrac && len(pool) > 0:
			opp, oppSide = pool[t.r.Intn(len(pool))], t.r.Intn(2)
		}
		var traj []step
		s := t.g.Start()
		for !s.Over() {
			var a int
			if s.Player() == oppSide {
				a = opp(s, t.r)
			} else {
				var st step
				a, st = t.act(s)
				traj = append(traj, st)
			}
			s = s.Play(a)
		}
		for k, st := range traj {
			R := s.Reward(st.player) * float32(math.Pow(float64(cfg.Gamma), float64(len(traj)-1-k)))
			adv := R
			if cfg.Baseline {
				adv -= t.base
				t.base += 0.001 * (R - t.base)
			}
			t.learn(st, adv, cfg.LR)
		}
		if cfg.PoolEvery > 0 && game%cfg.PoolEvery == 0 {
			snaps = append(snaps, t.net.Clone())
			pool = append(pool, Sampled(t.g, snaps[len(snaps)-1]))
			if len(snaps) > cfg.PoolSize {
				snaps, pool = snaps[1:], pool[1:]
			}
		}
		if cfg.Progress != nil && cfg.ProgressEvery > 0 && game%cfg.ProgressEvery == 0 {
			cfg.Progress(game)
		}
	}
}
