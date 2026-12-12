// Trains a tic-tac-toe policy with several strategies using package train and
// compares them. Package nn alone is enough to train; train just packages the recipe.
package main

import (
	"fmt"
	"time"

	nn "github.com/rchen-dev/lightweight-nn"
	"github.com/rchen-dev/lightweight-nn/train"
)

func main() {
	g := Game{}
	perfect := Minimax()
	random := train.Random(g)
	ceiling := train.Evaluate(g, perfect, random, 4000, 9)
	fmt.Printf("perfect minimax vs random: first %v  second %v   (the ceiling)\n\n", ceiling.First, ceiling.Second)

	plain := struct{ train.Game }{g} // hides the Symmetric extension
	type variant struct {
		name  string
		game  train.Game
		tweak func(*train.Config)
	}
	variants := []variant{
		{"self-play + random opponent", plain, func(c *train.Config) { c.PoolFrac = 0 }},
		{"+ opponent pool (default)", plain, func(c *train.Config) {}},
		{"+ symmetry", g, func(c *train.Config) {}},
		{"+ baseline", plain, func(c *train.Config) { c.Baseline = true }},
		{"warm-up only", plain, func(c *train.Config) { c.Teacher, c.ImitateGames, c.Games = perfect, 20000, 0 }},
		{"warm-up only + symmetry", g, func(c *train.Config) { c.Teacher, c.ImitateGames, c.Games = perfect, 20000, 0 }},
		{"warm-up + gentle self-play", plain, func(c *train.Config) {
			c.Teacher, c.ImitateGames, c.LR, c.Games = perfect, 20000, 0.0005, 30000
		}},
	}
	var best *nn.Net
	for _, v := range variants {
		cfg := train.DefaultConfig()
		v.tweak(&cfg)
		net := nn.New(1, 9, 64, 9)
		start := time.Now()
		if err := train.Train(v.game, net, cfg); err != nil {
			panic(err)
		}
		vr := train.Evaluate(g, train.Greedy(g, net), random, 4000, 5)
		vp := train.Evaluate(g, train.Greedy(g, net), perfect, 1000, 6)
		fmt.Printf("%-32s %5.1fs  vs random first %v second %v | vs perfect lose %d/%d\n",
			v.name, time.Since(start).Seconds(), vr.First, vr.Second, vp.First.Loss+vp.Second.Loss, 1000)
		best = net // the last variant (warm-up + gentle self-play) is the one exported
	}
	best.Save("ttt.json")
	best.SaveBinary("ttt.bin")
	best.ExportGasScript("ttt.gas", "decide", true)
	best.ExportGo("ttt_model.go", "main", "TicTacToe")
}
