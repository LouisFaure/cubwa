# Python API

{func}`~cubwa.mem.mem` runs the whole alignment, as `cubwa mem` does. Load
the index first with {meth}`BwaIndex.load <cubwa.index.BwaIndex.load>` to
align several samples with one copy of the index on the GPU.

```python
from cubwa.index import BwaIndex
from cubwa.mem import mem
from cubwa.options import MemOptions

index = BwaIndex.load("GRCh38/genome.fa")
mem(index, "s1_R1.fq.gz", "s1.bam", r2="s1_R2.fq.gz",
    opt=MemOptions(chunk_size=10_000_000))
```

The stages of {doc}`pipeline` are functions of their modules, but they are
not a stable API yet.

```{eval-rst}
.. currentmodule:: cubwa

.. autosummary::
   :toctree: generated
   :nosignatures:

   mem.mem
   index.BwaIndex
   options.MemOptions
```
