# lightweight-nn

Tiny dependency-free MLP in Go for simple games and agent tooling. Tanh hidden layers, linear output, SGD.
`Backward` takes dLoss/dOutput, so it works for supervised, value/TD and policy-gradient training.

```go
net := nn.New(seed, 9, 64, 9)
out := net.Forward(in)
net.Backward(grad, lr)
```

Example: `go run ./examples/tictactoe` (self-play REINFORCE, ~98% wins as X / ~81% as O vs random).
Planned: minibatches, Adam.

## Export after training
```go
net.SaveBinary("m.bin")                       // compact weights; nn.LoadBinary to reload
net.ExportGo("model.go", "mypkg", "MyGame")  // standalone file: MyGameForward(in) []float32, no deps
```
Exported Go is inference-only, has no import of this package, and is checked against the net in `export_test.go`.

## Run the net inside simple-gas-vm
```go
net.ExportGasScript("model.gas", "decide", true) // masked: params x0..xN float, m0..mK bool, returns best legal index
```
The script uses [simple-gas-vm](https://github.com/rchen-dev/simple-gas-vm) floats, constant tables and arrays. It matches `Net.Forward` bit for bit on the same architecture (verified on all 4,854 sampled boards in `examples/gasvm`, a separate module so this package stays dependency-free). The tic-tac-toe net costs about 26k gas per move.
