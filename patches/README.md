# Local Dependency Patches

This directory stores small local modifications to external repositories that
are tracked as Git submodules.

## AlphaGen

`alphagen_medical_extensions.patch` records the local AlphaGen changes used by
the older formula-zoo route:

- adds a `Slope` rolling operator;
- serializes pool weights as floats;
- records the best expression pool separately from the latest pool.

Apply from the project root after initializing submodules:

```bash
git -C alphagen apply ../patches/alphagen_medical_extensions.patch
```
