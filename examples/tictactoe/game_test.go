package main

import (
	"math/rand"
	"sort"
	"testing"

	nn "github.com/rchen-dev/lightweight-nn"
	"github.com/rchen-dev/lightweight-nn/train"
)

func TestSymmetriesPreserveTheGame(t *testing.T) {
	perms := Game{}.Symmetries()
	seen := map[[9]int]bool{}
	for _, p := range perms {
		var key [9]int
		copy(key[:], p)
		seen[key] = true
		sorted := append([]int(nil), p...)
		sort.Ints(sorted)
		for i, v := range sorted {
			if v != i {
				t.Fatalf("%v is not a permutation", p)
			}
		}
	}
	if len(seen) != 8 {
		t.Fatalf("expected 8 distinct symmetries, got %d", len(seen))
	}
	r := rand.New(rand.NewSource(1))
	for k := 0; k < 2000; k++ {
		var b Board
		for i := range b.cells {
			b.cells[i] = int8(r.Intn(3) - 1)
		}
		for _, p := range perms {
			var q Board
			for i, c := range b.cells {
				q.cells[p[i]] = c
			}
			if winners(q) != winners(b) {
				t.Fatalf("symmetry %v changes the winner of %v", p, b.cells)
			}
		}
	}
}

func TestMinimaxNeverLoses(t *testing.T) {
	g := Game{}
	rep := train.Evaluate(g, Minimax(), Minimax(), 200, 1)
	if rep.First.Loss+rep.Second.Loss != 0 || rep.First.Win+rep.Second.Win != 0 {
		t.Fatalf("perfect play must always draw itself: %+v", rep)
	}
}

// Imitating a teacher and then gentle self-play should reach perfect play.
func TestTeacherWarmupReachesPerfectPlay(t *testing.T) {
	g := Game{}
	cfg := train.DefaultConfig()
	cfg.Teacher, cfg.ImitateGames, cfg.LR, cfg.Games = Minimax(), 20000, 0.0005, 30000
	net := nn.New(1, 9, 64, 9)
	if err := train.Train(struct{ train.Game }{g}, net, cfg); err != nil {
		t.Fatal(err)
	}
	vp := train.Evaluate(g, train.Greedy(g, net), Minimax(), 400, 2)
	if l := vp.First.Loss + vp.Second.Loss; l != 0 {
		t.Fatalf("lost %d games to perfect play", l)
	}
	vr := train.Evaluate(g, train.Greedy(g, net), train.Random(g), 1000, 3)
	if vr.First.Win < 450 || vr.Second.Win < 350 {
		t.Fatalf("too weak against random: %+v", vr)
	}
}

func TestSelfPlayBeatsRandomAndSymmetryIsOnPolicy(t *testing.T) {
	g := Game{}
	for name, game := range map[string]train.Game{"plain": struct{ train.Game }{g}, "symmetric": g} {
		cfg := train.DefaultConfig()
		cfg.Games = 60000
		net := nn.New(1, 9, 64, 9)
		if err := train.Train(game, net, cfg); err != nil {
			t.Fatal(err)
		}
		r := train.Evaluate(g, train.Greedy(g, net), train.Random(g), 1000, 4)
		if r.First.Win < 400 || r.Second.Win < 250 {
			t.Errorf("%s: win counts too low: %+v", name, r)
		}
	}
}

// winners reports which marks have a complete line. Random boards can have
// both, which Board.winner resolves by line order, so compare the whole set.
func winners(b Board) (set [2]bool) {
	for _, l := range lines {
		if m := b.cells[l[0]]; m != 0 && m == b.cells[l[1]] && m == b.cells[l[2]] {
			set[(1-m)/2] = true
		}
	}
	return
}
