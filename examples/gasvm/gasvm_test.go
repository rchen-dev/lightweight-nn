// Verifies that a net exported with GasScript runs in simple-gas-vm and
// produces bit-identical outputs to Net.Forward. This lives in its own module
// so the main package stays dependency-free.
package gasvm_test

import (
	"context"
	"math"
	"math/rand"
	"testing"

	nn "github.com/rchen-dev/lightweight-nn"
	gasvm "github.com/rchen-dev/simple-gas-vm"
)

func compile(t *testing.T, n *nn.Net, masked bool) (*gasvm.VM, *gasvm.Program) {
	t.Helper()
	src, err := n.GasScript("run", masked)
	if err != nil {
		t.Fatal(err)
	}
	vm, err := gasvm.New(gasvm.Config{})
	if err != nil {
		t.Fatal(err)
	}
	p, err := vm.Compile(src)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	// The saved bytecode must behave the same as the compiled program.
	data, err := p.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	if p, err = gasvm.Load(data); err != nil {
		t.Fatal(err)
	}
	return vm, p
}

func TestSingleOutputIsBitExact(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, sizes := range [][]int{{4, 8, 1}, {6, 16, 16, 1}, {1, 1}} {
		n := nn.New(7, sizes...)
		vm, p := compile(t, n, false)
		for k := 0; k < 200; k++ {
			in := make([]float32, sizes[0])
			args := make([]gasvm.Value, len(in))
			for i := range in {
				in[i] = float32(r.NormFloat64() * 2)
				args[i] = gasvm.FloatValue(in[i])
			}
			res, err := vm.Run(context.Background(), p, "run", 1<<30, args...)
			if err != nil {
				t.Fatal(err)
			}
			got, _ := res.Value.Float32()
			if want := n.Forward(in)[0]; math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("%v: got %v want %v", sizes, got, want)
			}
		}
	}
}

func TestMaskedArgmaxMatches(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	n := nn.New(3, 9, 24, 9)
	vm, p := compile(t, n, true)
	for k := 0; k < 500; k++ {
		in := make([]float32, 9)
		mask := make([]bool, 9)
		var args []gasvm.Value
		for i := range in {
			in[i] = float32(r.Intn(3) - 1)
			args = append(args, gasvm.FloatValue(in[i]))
		}
		for i := range mask {
			mask[i] = r.Intn(3) > 0
		}
		for _, m := range mask {
			args = append(args, gasvm.BoolValue(m))
		}
		want := -1
		for i, v := range n.Forward(in) {
			if mask[i] && (want < 0 || v > n.Forward(in)[want]) {
				want = i
			}
		}
		res, err := vm.Run(context.Background(), p, "run", 1<<30, args...)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := res.Value.Int32(); int(got) != want {
			t.Fatalf("got %d want %d", got, want)
		}
	}
}

// TestTrainedTicTacToe uses the net saved by examples/tictactoe, if present.
func TestTrainedTicTacToe(t *testing.T) {
	n, err := nn.Load("../tictactoe/ttt.json")
	if err != nil {
		t.Skip("run examples/tictactoe first to produce ttt.json")
	}
	vm, p := compile(t, n, true)
	r := rand.New(rand.NewSource(3))
	var maxGas uint32
	boards := 0
	for k := 0; k < 5000; k++ {
		in := make([]float32, 9)
		var args []gasvm.Value
		var legal []bool
		any := false
		for i := range in {
			c := r.Intn(3) - 1
			in[i] = float32(c)
			args = append(args, gasvm.FloatValue(in[i]))
			legal = append(legal, c == 0)
			any = any || c == 0
		}
		if !any {
			continue
		}
		for _, m := range legal {
			args = append(args, gasvm.BoolValue(m))
		}
		want, best := -1, float32(0)
		for i, v := range n.Forward(in) {
			if legal[i] && (want < 0 || v > best) {
				want, best = i, v
			}
		}
		res, err := vm.Run(context.Background(), p, "run", 1<<30, args...)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := res.Value.Int32(); int(got) != want {
			t.Fatalf("board %v: got %d want %d", in, got, want)
		}
		maxGas = max(maxGas, res.GasUsed)
		boards++
	}
	t.Logf("%d/%d boards identical to the Go net, %d gas per move", boards, boards, maxGas)
}
