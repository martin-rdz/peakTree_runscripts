
# peakTree runscripts

Collection of scripts to process data with peakTree (and peako).
With the [ongoing refactoring](https://github.com/martin-rdz/peakTree/issues/8), the structure changed quite a bit.
Major advantages are the more modular setup and the faster processing times, especially on multi-core setups.
Part of the modularization is to separate the core of peakTree from the runscripts.

## Requirements

- [peakTree core](https://github.com/martin-rdz/peakTree)
- [peako](https://github.com/ti-vo/pyPEAKO/tree/adapt_peakTree_update), if the peak finding parameters should be optimized (at the moment, the `adapt_peaktree_update` branch has to be selected manually).








## Legacy peakTree
The previous version of peakTree is still available: https://github.com/martin-rdz/peakTree_legacy