# Data

Place the original supplied review CSV in this directory as `reviews.csv`.

The training pipeline requires `Text` and `Score` columns. The supplied dataset has 45,164 rows and 10 columns; the CSV is not redistributed because its source and redistribution permissions have not been independently verified.

Alternatively, pass the path without renaming the source file:

```bash
python train.py --data "/path/to/Reviews_downsampled_25MB.csv"
```
