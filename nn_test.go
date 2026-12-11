package nn

import "testing"

// XOR proves backprop is correct.
func TestXOR(t *testing.T) {
	n := New(1, 2, 8, 1)
	X := [][]float32{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	Y := []float32{0, 1, 1, 0}
	g := make([]float32, 1)
	for e := 0; e < 5000; e++ {
		for i, x := range X {
			g[0] = n.Forward(x)[0] - Y[i] // MSE grad
			n.Backward(g, 0.05)
		}
	}
	for i, x := range X {
		if d := n.Forward(x)[0] - Y[i]; d > 0.1 || d < -0.1 {
			t.Fatalf("xor %v -> %v want %v", x, n.Forward(x)[0], Y[i])
		}
	}
}

func BenchmarkForward9x32x9(b *testing.B) {
	n := New(1, 9, 32, 9)
	in := make([]float32, 9)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		n.Forward(in)
	}
}

func BenchmarkTrainStep9x32x9(b *testing.B) {
	n := New(1, 9, 32, 9)
	in, g := make([]float32, 9), make([]float32, 9)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		n.Forward(in)
		n.Backward(g, 0.01)
	}
}
