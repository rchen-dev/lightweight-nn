package nn

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestBinaryRoundTrip(t *testing.T) {
	n := New(3, 4, 6, 2)
	p := filepath.Join(t.TempDir(), "m.bin")
	if err := n.SaveBinary(p); err != nil {
		t.Fatal(err)
	}
	m, err := LoadBinary(p)
	if err != nil {
		t.Fatal(err)
	}
	in := []float32{.1, -.2, .3, .9}
	a, b := n.Forward(in), m.Forward(in)
	if a[0] != b[0] || a[1] != b[1] {
		t.Fatalf("mismatch %v %v", a, b)
	}
}

// Generates Go source, compiles it in a throwaway module, and compares outputs.
func TestExportGoMatches(t *testing.T) {
	n := New(5, 3, 5, 2)
	in := []float32{.5, -.25, 1}
	want := n.Forward(in)
	dir := t.TempDir()
	if err := n.ExportGo(filepath.Join(dir, "model.go"), "main", "Demo"); err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "go.mod"), []byte("module demo\n\ngo 1.22\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "main.go"), []byte(`package main
import "fmt"
func main() { o := DemoForward([]float32{.5, -.25, 1}); fmt.Printf("%v %v", o[0], o[1]) }
`), 0o644)
	out, err := exec.Command("go", "run", "-C", dir, ".").CombinedOutput()
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if exp := fmtPair(want); string(out) != exp {
		t.Fatalf("got %q want %q", out, exp)
	}
}

func fmtPair(o []float32) string { return fmt.Sprintf("%v %v", o[0], o[1]) }
