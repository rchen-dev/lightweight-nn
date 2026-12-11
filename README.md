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
