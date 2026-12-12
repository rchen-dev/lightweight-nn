// REINFORCE self-play on tic-tac-toe using only package nn.
package main

import (
	"fmt"
	"math"
	"math/rand"

	"github.com/rchen-dev/lightweight-nn"
)

type Board [9]int8 // 1 = X, -1 = O, 0 = empty

var lines = [8][3]int{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6}, {1, 4, 7}, {2, 5, 8}, {0, 4, 8}, {2, 4, 6}}

func (b *Board) winner() int8 {
	for _, l := range lines {
		if s := b[l[0]]; s != 0 && s == b[l[1]] && s == b[l[2]] {
			return s
		}
	}
	return 0
}
func (b *Board) full() bool {
	for _, c := range b {
		if c == 0 {
			return false
		}
	}
	return true
}

// encode from the mover's perspective: +1 mine, -1 theirs.
func (b *Board) encode(me int8, in []float32, mask []bool) {
	for i, c := range b {
		in[i] = float32(c * me)
		mask[i] = c == 0
	}
}

type step struct {
	in     [9]float32
	mask   [9]bool
	action int
	player int8
}

func main() {
	r := rand.New(rand.NewSource(42))
	net := nn.New(1, 9, 64, 9)
	probs, grad := make([]float32, 9), make([]float32, 9)
	const lr, episodes, gamma = 0.005, 200000, 0.9

	for ep := 1; ep <= episodes; ep++ {
		var b Board
		var traj []step
		me := int8(1)
		var w int8
		randSide := int8(0) // half the games: one side plays random (not trained)
		if r.Intn(2) == 0 {
			randSide = int8(r.Intn(2)*2 - 1)
		}
		for !b.full() && w == 0 {
			var s step
			s.player = me
			b.encode(me, s.in[:], s.mask[:])
			if me == randSide {
				for s.action = r.Intn(9); !s.mask[s.action]; s.action = r.Intn(9) {
				}
				b[s.action] = me
				w, me = b.winner(), -me
				continue
			}
			nn.Softmax(net.Forward(s.in[:]), s.mask[:], probs)
			s.action = nn.Sample(probs, r)
			traj = append(traj, s)
			b[s.action] = me
			w = b.winner()
			me = -me
		}
		for k, s := range traj { // reward ±1/0, discounted toward early moves
			R := float32(0)
			if w != 0 {
				R = float32(w*s.player) * float32(math.Pow(gamma, float64(len(traj)-1-k)))
			}
			nn.Softmax(net.Forward(s.in[:]), s.mask[:], probs)
			for i := range grad { // d(-R·log p)/dlogit = -R·(onehot - p)
				grad[i] = R * probs[i]
			}
			grad[s.action] -= R
			net.Backward(grad, lr)
		}
		if ep%50000 == 0 {
			x, o := eval(net, 1, 2000), eval(net, -1, 2000)
			fmt.Printf("ep %6d  vs random as X: %v   as O: %v\n", ep, x, o)
		}
	}
	net.Save("ttt.json")                              // reloadable for more training
	net.SaveBinary("ttt.bin")                         // compact weights
	net.ExportGasScript("ttt.gas", "decide", true)    // simple-gas-vm script (float/tables); masked argmax
	net.ExportGo("ttt_model.go", "main", "TicTacToe") // standalone inference code, no imports of nn
}

// eval plays greedy net vs uniform random; returns win/draw/loss %.
func eval(net *nn.Net, side int8, games int) [3]int {
	r := rand.New(rand.NewSource(7))
	var res [3]int
	in, mask := make([]float32, 9), make([]bool, 9)
	for g := 0; g < games; g++ {
		var b Board
		turn := int8(1)
		for !b.full() && b.winner() == 0 {
			b.encode(turn, in, mask)
			a := -1
			if turn == side {
				best := float32(-1e9)
				for i, v := range net.Forward(in) {
					if mask[i] && v > best {
						best, a = v, i
					}
				}
			} else {
				for a < 0 || !mask[a] {
					a = r.Intn(9)
				}
			}
			b[a] = turn
			turn = -turn
		}
		switch w := b.winner(); {
		case w == side:
			res[0]++
		case w == 0:
			res[1]++
		default:
			res[2]++
		}
	}
	for i := range res {
		res[i] = res[i] * 100 / games
	}
	return res
}
