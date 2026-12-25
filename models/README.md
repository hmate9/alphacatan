# The networks

| | `4p` | `1v1` |
| --- | --- | --- |
| Players | 4 | 2 |
| Points to win | 10 | 15 |
| Trades between players | yes | no |
| Most cards kept on a seven | 7 | 9 |
| Friendly robber | no | protects players below 3 points |
| Width, layers, heads | 128, 4, 4 | 192, 6, 6 |
| Parameters used to play | 1.1M | 3.8M |
| Training | [recipe](../docs/training.md#recipe-the-4-player-network) | [recipe](../docs/training.md#recipe-the-1v1-network) |

Each network plays the rules it was trained on. It runs under others, but weaker.

## Files

- `checkpoint.pt` (with `checkpoint.pt.json`): for `catan_agent`, to play, evaluate or
  train further. From Python: `az_model.load_checkpoint("models/4p/checkpoint.pt")` in
  `tools/`.
- `model.onnx`: the same network for any ONNX runtime.
- `model.json`: network shape and rules.

`4p/checkpoint.pt` was rebuilt from the ONNX file. Parts it does not need for playing
start fresh when you train on: the hidden-card, final-board and dice heads, and the
pooled value branch, which is newer than this network and adds nothing until trained.
`tools/test_models.py` checks that all forms of a network give the same answers.

## ONNX inputs and outputs

| Name | Shape | |
| --- | --- | --- |
| `obs` | `[batch, 2977]` float32 | The position as the player to move sees it: `GameState::EncodeObservation` |
| `logits` | `[batch, 326]` | One per action (`kAct...` in `include/catan/game.hpp`). Mask the illegal ones, then softmax |
| `value_logits` | `[batch, 4]` | Softmax gives each seat's chance to win; seat 0 is the player to move |
| `vp` | `[batch, 4]` | Expected final points per seat, divided by 10 |

`tools/onnx_library.py` is a complete example that plays games this way.

## License

The weights and checkpoints in this folder, in every format, are under the
[PolyForm Noncommercial License 1.0.0](../LICENSE), like the code. So are networks
fine-tuned, trained further or converted from them. Commercial use needs a separate
license from [@hmate9](https://github.com/hmate9).
