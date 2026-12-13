// Package nn is a tiny dependency-free MLP: tanh hidden layers, linear output,
// SGD backprop. Backward takes dLoss/dOutput, so it serves supervised (MSE),
// value (TD) and policy-gradient training alike. Not goroutine-safe: one Net
// per goroutine (use Clone). Forward/Backward do not allocate.
package nn

import (
	"encoding/json"
	"math"
	"math/rand"
	"os"
)

type Net struct {
	Sizes []int       `json:"sizes"`
	W     [][]float32 `json:"w"` // W[l] is out x in, row-major
	B     [][]float32 `json:"b"`
	a, d  [][]float32 // activations (a[0]=input), deltas per layer
}

// New builds a net, e.g. New(1, 9, 32, 9). Xavier-style init.
func New(seed int64, sizes ...int) *Net {
	r := rand.New(rand.NewSource(seed))
	n := &Net{Sizes: sizes}
	for l := 1; l < len(sizes); l++ {
		in, out := sizes[l-1], sizes[l]
		w := make([]float32, in*out)
		s := math.Sqrt(2.0 / float64(in+out))
		for i := range w {
			w[i] = float32(r.NormFloat64() * s)
		}
		n.W = append(n.W, w)
		n.B = append(n.B, make([]float32, out))
	}
	n.alloc()
	return n
}

func (n *Net) alloc() {
	n.a, n.d = nil, nil
	for _, s := range n.Sizes {
		n.a = append(n.a, make([]float32, s))
		n.d = append(n.d, make([]float32, s))
	}
}

// Forward returns the output slice (reused on next call; copy to keep).
func (n *Net) Forward(in []float32) []float32 {
	copy(n.a[0], in)
	last := len(n.W) - 1
	for l, w := range n.W {
		x, y, b := n.a[l], n.a[l+1], n.B[l]
		for o := range y {
			row := w[o*len(x) : (o+1)*len(x)]
			s := b[o]
			for i, xi := range x {
				s += float32(row[i] * xi)
			}
			if l < last {
				s = tanh(s)
			}
			y[o] = s
		}
	}
	return n.a[len(n.a)-1]
}

// Backward applies one SGD step using dLoss/dOutput for the most recent Forward.
func (n *Net) Backward(gradOut []float32, lr float32) {
	L := len(n.W)
	copy(n.d[L], gradOut)
	for l := L - 1; l >= 0; l-- {
		x, w, dy := n.a[l], n.W[l], n.d[l+1]
		if l > 0 { // propagate before updating weights
			dx := n.d[l]
			for i := range dx {
				dx[i] = 0
			}
			for o, g := range dy {
				row := w[o*len(x) : (o+1)*len(x)]
				for i := range dx {
					dx[i] += row[i] * g
				}
			}
			for i, xi := range x { // tanh'
				dx[i] *= 1 - xi*xi
			}
		}
		for o, g := range dy {
			row := w[o*len(x) : (o+1)*len(x)]
			g *= lr
			for i, xi := range x {
				row[i] -= g * xi
			}
			n.B[l][o] -= g
		}
	}
}

// Softmax over logits into out, skipping entries where mask[i] is false (nil = all legal).
func Softmax(logits []float32, mask []bool, out []float32) {
	m := float32(math.Inf(-1))
	for i, v := range logits {
		if (mask == nil || mask[i]) && v > m {
			m = v
		}
	}
	var sum float32
	for i, v := range logits {
		if mask != nil && !mask[i] {
			out[i] = 0
			continue
		}
		out[i] = float32(math.Exp(float64(v - m)))
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
}

// Sample draws an index from probabilities p.
func Sample(p []float32, r *rand.Rand) int {
	x, c := r.Float32(), float32(0)
	for i, v := range p {
		if c += v; x < c {
			return i
		}
	}
	for i := len(p) - 1; i >= 0; i-- { // rounding fallback: last legal
		if p[i] > 0 {
			return i
		}
	}
	return 0
}

func (n *Net) Clone() *Net {
	c := &Net{Sizes: n.Sizes}
	for l := range n.W {
		c.W = append(c.W, append([]float32(nil), n.W[l]...))
		c.B = append(c.B, append([]float32(nil), n.B[l]...))
	}
	c.alloc()
	return c
}

func (n *Net) Save(path string) error {
	b, err := json.Marshal(n)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func Load(path string) (*Net, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	n := &Net{}
	if err := json.Unmarshal(b, n); err != nil {
		return nil, err
	}
	n.alloc()
	return n, nil
}

func tanh(x float32) float32 { return float32(math.Tanh(float64(x))) }
