# CERT benchmark

How does SATARK do on data it was not built around? We ran it on release 4.2 of the
[CERT Insider Threat Test Dataset](https://doi.org/10.1184/R1/12841247.v1) from Carnegie
Mellon University, which many insider threat papers use. It simulates 1,000 people over 17
months, with 70 planted insiders.

**The short answer:** SATARK is good at spotting people who start working at night with a
USB disk, fair at spotting people who copy more than they used to, and poor at the third
kind of insider. It raises too many false alarms to run unattended.

## Results

"Flagged in time" means a risk of 0.7 or more on a day when the insider did something
malicious. Flags at any other time do not count.

| Scenario | Flagged in time |
| --- | --- |
| 1. Starts working after hours, uses a USB disk, and leaks data | 25 of 30 |
| 2. Looks for a new job, then copies far more to USB than before | 21 of 30 |
| 3. Administrator installs a keylogger on a supervisor's computer | 1 of 10 |

| False alarms | |
| --- | --- |
| Ordinary people flagged at least once in 17 months | 165 of 930 |
| False alerts per day, for 1,000 people | 15.9 |

Suppose an analyst can only review a few people a day, highest risk first:

| People reviewed per day | Insiders caught, of 70 | By counting files copied to USB instead |
| --- | --- | --- |
| 1 | 4 | 1 |
| 5 | 17 | 1 |
| 10 | 24 | 3 |
| 20 | 42 | 5 |

Over all insider days, the daily AUC is 0.55, where 0.5 is chance. By scenario it is 0.95,
0.51, and 0.51. Most insider days involve only web browsing or email: 654 of 966 leave
nothing in the logs SATARK reads. Counting files copied reaches 0.75 on this measure,
because it ranks small differences that SATARK does not report at all.

## How we measured

- **No tuning.** The detector ran with its default settings, and the rules were fixed before
  the first run.
- **No looking ahead.** Each day's risk uses only that day and earlier ones.
- **Three logs.** SATARK read sign-ins, USB connections, and files copied to USB. It does not
  read web or email logs, so what only shows there counts as a miss.
- **Not covered.** The dataset has no disk serial numbers, so it cannot test
  [shared USB disks](plugins/insider.md#shared-usb-disks).

The dataset is synthetic, and its authors say it contains unrealistically many insiders.
Results from papers that also use web and email logs, or that train on part of the answers,
are not directly comparable.

## Hiding names until the evidence is strong

Could security see threat scores without seeing who people are? In this experiment, a name
stays encrypted until SATARK's personal habits rule reaches its normal alert level of 0.7.
The [demo](https://github.com/kaushalbhavsar/satark/tree/main/examples/locked_identities)
shows it. We chose this rule after seeing results on release 4.2, so we fixed the rule and a
pass mark in public, then ran it once on release 5.2, which has twice as many people and a
fourth kind of insider.

| | Release 4.2 | Release 5.2, unseen | Pass mark |
| --- | --- | --- | --- |
| Ordinary people exposed in 17 months | 1 of 930 (0.1%) | 6 of 1,901 (0.3%) | At most 1% |
| After-hours USB insiders identified in time | 25 of 30 | 23 of 29 | At least half |
| All insiders identified at any time | 26 of 70 | 27 of 99 | |

It passed. It still finds only one kind of insider. With all rules on, release 5.2 gives 52 of
99 insiders flagged in time, but 268 of 1,901 ordinary people are flagged at least once.

Both releases come from the same simulator, so this is not evidence from a real workplace.

## What the benchmark changed

The first run flagged only 1 of 30 insiders in scenario 1 in time. It exposed a bug: a
person's history left out days on which nothing was scored, so people with a quiet past
were never assessed. Counting every active day, as documented, raised that to 25 of 30 and
added one ordinary person to the false alarms. Scenarios 2 and 3 did not change.

Any tuning from here should be measured on other data, because releases 4.2 and 5.2 are no
longer unseen.

## Run it yourself

Download `r4.2.tar.bz2` (4.8 GB) and `answers.tar.bz2` from the link above, then:

```bash
mkdir cert
tar xjf answers.tar.bz2 -C cert
tar xjf r4.2.tar.bz2 -C cert r4.2/logon.csv r4.2/device.csv r4.2/file.csv
uv run python benchmarks/cert.py cert
```

For release 5.2, extract the same three files from `r5.2.tar.bz2` and add `--release 5.2`.

Dataset: Lindauer, Brian (2020). *Insider Threat Test Dataset*. Carnegie Mellon University.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
