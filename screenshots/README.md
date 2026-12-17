# Screenshots of the benchmark site

The benchmark site shows every result of the benchmark in six views. These screenshots show each
view for benchmark 1.1.0, CIFAR10-DVS and dirty-label attacks. The site itself, with every
selection, is in `review-site/`.

## 1. Matrix

Attack success rate of every attack (rows) against every defense (columns), as the mean and
standard deviation over three seeds.

![Matrix view](1-matrix.png)

## 2. Compare

One attack, here Sneaky Static, across every defense.

![Compare view](2-compare.png)

## 3. Pareto

Clean accuracy after each defense against 100 minus the attack success rate, one plot per group
of attacks.

![Pareto view](3-pareto.png)

## 4. Table

Every cell with its seeds, verification status, device and metrics (first rows).

![Table view](4-table.png)

## 5. Replications

Each ported attack rerun in the setting of its paper, next to the number the paper reports.

![Replications view](5-replications.png)

## 6. Methods

The card of each attack and defense (first rows).

![Methods view](6-methods.png)
