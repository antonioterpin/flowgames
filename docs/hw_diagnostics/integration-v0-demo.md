# Integration V0: demonstrations

Complete hardware integration tests for V0 components. Two variants are available:

1. **Simple Demo**: Direct hardware driver control, quick verification without distributed agents
2. **Full Pipeline Demo**: Complete FlowGames orchestration with RPC, distributed agents, and remote vision

---

## Simple hardware demo

### Usage examples

#### Run with default parameters

Default: Maxon at 2 Hz sinusoid (150 RPM amplitude, 0 RPM bias); Apisqueen at 0.235 steady speed.

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.demo
```

#### Customize Maxon frequency and amplitude

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.demo \
    --maxon-freq 1.5 --maxon-ampl 200
```

#### Customize all parameters

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8274.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.demo \
    --maxon-freq 0.5 --maxon-ampl 100 --maxon-bias 50 --apisqueen-speed 0.3
```

### Parameters

- `--maxon-freq FREQ`: Maxon sinusoid frequency in Hz (0.0 for constant speed; default: 2.0)
- `--maxon-ampl AMPL`: Maxon sinusoid amplitude in RPM (or constant speed if freq = 0; default: 150.0)
- `--maxon-bias BIAS`: Maxon sinusoid bias/offset in RPM (default: 0.0)
- `--apisqueen-speed SPEED`: Apisqueen constant speed, normalized [-1, 1] (default: 0.235)

---

## Full pipeline demo (with remote vision)

### Usage examples

#### Run the full pipeline with default parameters

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8874.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.demo_with_remote.run
```

Then open http://127.0.0.1:9925/ to view the dashboard.

#### Customize all parameters

```bash
GOGGLES_SOCKET=/run/user/$UID/gg-8874.sock uv run python -m \
    tests.hw_diagnostics.integration_v0.demo_with_remote.run \
    --maxon-freq 0.5 --maxon-ampl 100 --maxon-bias 50 --apisqueen-speed 0.3
```

### Parameters

- `--maxon-freq FREQ`: Maxon sinusoid frequency in Hz (0.0 for constant speed; default: 2.0)
- `--maxon-ampl AMPL`: Maxon amplitude in RPM
- `--maxon-bias BIAS`: Maxon sinusoid bias/offset in RPM (default: 0.0)
- `--apisqueen-speed SPEED`: Apisqueen constant speed, normalized [-1, 1] (default: 0.235)
