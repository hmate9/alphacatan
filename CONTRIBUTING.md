# Contributing

Bug reports, fixes and experiments are welcome. For a large change, open an issue first.

Before a pull request:

```bash
cmake -S . -B build -DCATAN_ENABLE_TORCH=OFF && cmake --build build -j && build/catan_tests   # rules and search
./alphazero.sh --build-only                                                                   # the trainer builds
.venv/bin/python -m pip install -r requirements-tools.txt && .venv/bin/python tools/test_models.py
```

- A change to the rules or to what a player can see needs a test in `tests/test_main.cpp`,
  and a new `kRulesVersion` if saved games no longer replay.
- `tools/az_model.py` mirrors `src/az_network.cpp`; change them together.
- The networks in `models/` depend on the action and observation layout in
  `include/catan/game.hpp`. Changing it makes them unusable.
- A claim that something plays better needs a match and its interval:
  [docs/evaluation.md](docs/evaluation.md).

## License of contributions

The project is under the [PolyForm Noncommercial License 1.0.0](LICENSE) and is also
offered under separate commercial licenses. By opening a pull request you confirm that
the work is yours to give, and you grant Mate Hegedus a perpetual, worldwide,
irrevocable, royalty-free right to use, change, distribute and license it under any
terms, including commercial ones. You keep the copyright in your contribution.
