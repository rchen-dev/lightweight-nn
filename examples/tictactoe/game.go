package main

import (
	"math/rand"

	"github.com/rchen-dev/lightweight-nn/train"
)

// Board holds 1 for player 0 (X), -1 for player 1 (O), 0 for empty.
type Board struct {
	cells [9]int8
	turn  int
}

var lines = [8][3]int{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6}, {1, 4, 7}, {2, 5, 8}, {0, 4, 8}, {2, 4, 6}}

func (b Board) winner() int8 {
	for _, l := range lines {
		if s := b.cells[l[0]]; s != 0 && s == b.cells[l[1]] && s == b.cells[l[2]] {
			return s
		}
	}
	return 0
}

func (b Board) full() bool {
	for _, c := range b.cells {
		if c == 0 {
			return false
		}
	}
	return true
}

func (b Board) Player() int { return b.turn }
func (b Board) Over() bool  { return b.winner() != 0 || b.full() }

func (b Board) mark() int8 { return int8(1 - 2*b.turn) }

func (b Board) Encode(in []float32) {
	m := b.mark()
	for i, c := range b.cells {
		in[i] = float32(c * m)
	}
}

func (b Board) Legal(mask []bool) {
	for i, c := range b.cells {
		mask[i] = c == 0
	}
}

func (b Board) Play(a int) train.State {
	b.cells[a] = b.mark()
	b.turn = 1 - b.turn
	return b
}

func (b Board) Reward(player int) float32 {
	w := b.winner()
	if w == 0 {
		return 0
	}
	if (w == 1) == (player == 0) {
		return 1
	}
	return -1
}

// Game implements train.Game and train.Symmetric.
type Game struct{}

func (Game) InputSize() int     { return 9 }
func (Game) Actions() int       { return 9 }
func (Game) Start() train.State { return Board{} }

// Symmetries returns the 8 rotations and mirrors of the 3x3 board.
func (Game) Symmetries() [][]int {
	rot := func(p [9]int) (q [9]int) { // rotate 90 degrees: cell (r,c) -> (c, 2-r)
		for i := 0; i < 9; i++ {
			r, c := i/3, i%3
			q[i] = p[c*3+(2-r)]
		}
		return
	}
	mirror := func(p [9]int) (q [9]int) {
		for i := 0; i < 9; i++ {
			q[i] = p[(i/3)*3+(2-i%3)]
		}
		return
	}
	id := [9]int{0, 1, 2, 3, 4, 5, 6, 7, 8}
	var out [][]int
	for _, base := range [][9]int{id, mirror(id)} {
		p := base
		for k := 0; k < 4; k++ {
			cp := p
			out = append(out, cp[:])
			p = rot(p)
		}
	}
	return out
}

// Minimax is a perfect player (random among equally good moves). It is the
// teacher for imitation and the yardstick for evaluation.
func Minimax() train.Policy {
	memo := map[Board]int{}
	var value func(b Board) int // value for the player to move
	value = func(b Board) int {
		if b.Over() {
			return int(b.Reward(b.turn))
		}
		if v, ok := memo[b]; ok {
			return v
		}
		best := -2
		for a, c := range b.cells {
			if c == 0 {
				if v := -value(b.Play(a).(Board)); v > best {
					best = v
				}
			}
		}
		memo[b] = best
		return best
	}
	return func(s train.State, r *rand.Rand) int {
		b := s.(Board)
		best, picks := -2, []int(nil)
		for a, c := range b.cells {
			if c != 0 {
				continue
			}
			v := -value(b.Play(a).(Board))
			if v > best {
				best, picks = v, picks[:0]
			}
			if v == best {
				picks = append(picks, a)
			}
		}
		return picks[r.Intn(len(picks))]
	}
}
