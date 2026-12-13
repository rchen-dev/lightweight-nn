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

### Hybrid scripts: rules plus nets
To let a hand-written script decide when to ask a net, export only the weights:
```go
net.ExportGasTables("hit.gvm", "hit") // tables hit_w0, hit_b0, ... plus the calls as a comment
```
Paste the tables into your script, fill an input array from whatever the host exposes, and run each layer with `dense` (simple-gas-vm builds that have it). Prefixes keep several nets apart in one script. Outputs are plain floats, so the script decides what they mean.

## Optional: `train` helpers
`nn` works on its own. The `train` package is a convenience for two-player turn-based games: implement `train.Game` and `train.State` (encode, legal moves, play, reward) and call `train.Train(game, net, train.DefaultConfig())`. It offers opponent mixing (random and older snapshots), optional teacher imitation, optional board symmetries (`train.Symmetric`), a reward baseline, and `train.Evaluate` to measure a policy against another.

What we measured on tic-tac-toe (`go run ./examples/tictactoe`, a 9-64-9 net; wins out of 2000 games against random, ceiling from perfect play: 1936 as first, 1561 as second):

| Recipe | Result |
| --- | --- |
| Self-play against random | beats random, but loses 485 of 1000 games to perfect play |
| + older-snapshot opponents (default) | loses 318 of 1000 to perfect play |
| + symmetry | beats random best (1955 / 1652) but loses every game to perfect play |
| Teacher warm-up, then gentle self-play (lr 0.0005) | 1918 / 1623 wins, 0 losses to perfect play |

Take-aways: a teacher or solver, when you can build one, is the strongest lever. Self-play alone learns to beat weak opponents and can stay exploitable. Symmetry is applied on-policy in self-play (acting and learning in the same transformed view); applying it only to the update biases the gradient.
