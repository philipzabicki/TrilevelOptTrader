## PnL per episode (USD, start 100 USDC)

| period | variant | episodes | PnL net | BTC move | exec vs mark | fees | funding | bad debt | turnover USD | share > 0 | residual max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | central | 5120 | -0.6058 | 0.1946 | -0.0203 | -0.7829 | 0.0028 | 0.0000 | 1,739.8 | 0.4289 | 0.0000 |
| A | adverse | 5120 | -0.6066 | 0.1963 | -0.0227 | -0.7830 | 0.0028 | 0.0000 | 1,739.9 | 0.4289 | 0.0000 |
| B | central | 2560 | -1.1110 | -0.1207 | -0.0000 | -1.0014 | 0.0111 | 0.0000 | 2,225.4 | 0.4449 | 0.0000 |
| B | adverse | 2560 | -1.0940 | -0.0953 | -0.0069 | -1.0029 | 0.0111 | 0.0000 | 2,228.6 | 0.4449 | 0.0000 |
| C | central | 2560 | -1.1177 | -0.2443 | 0.0038 | -0.8953 | 0.0181 | 0.0000 | 1,989.5 | 0.3766 | 0.0000 |
| C | adverse | 2560 | -1.1173 | -0.2431 | 0.0030 | -0.8952 | 0.0181 | 0.0000 | 1,989.3 | 0.3770 | 0.0000 |


## Exits and fills

| period | variant | SL exits | SL partial | TP exits | TP partial | auto-cancelled | taker fills | maker fills | liquidations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | central | 200 | 0 | 436 | 0 | 505 | 14062 | 0 | 13 |
| A | adverse | 199 | 2 | 436 | 0 | 502 | 14124 | 0 | 13 |
| B | central | 344 | 0 | 570 | 0 | 741 | 8919 | 0 | 22 |
| B | adverse | 347 | 0 | 573 | 0 | 745 | 8981 | 0 | 22 |
| C | central | 65 | 0 | 105 | 0 | 130 | 6487 | 0 | 2 |
| C | adverse | 65 | 0 | 105 | 0 | 130 | 6487 | 0 | 2 |


## Trigger vs fill (bps; positive = worse for the trader)

| period | variant | kind | measure | n | p5 | median | mean | p95 | max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | central | SL | mark_vs_threshold | 200 | 0.0000 | 3.4356 | 5.9918 | 19.3 | 40.0 |
| A | central | SL | fill_vs_threshold | 200 | 0.2793 | 3.7798 | 6.9614 | 25.5 | 40.0 |
| A | central | SL | fill_vs_mark | 200 | -1.7354 | 0.1404 | 0.9691 | 8.5185 | 14.4 |
| A | central | TP | mark_vs_threshold | 436 | -31.0 | -3.3200 | -7.0084 | -0.1399 | 0.0000 |
| A | central | TP | fill_vs_threshold | 436 | -29.8 | -3.4399 | -7.1139 | 0.1333 | 7.2014 |
| A | central | TP | fill_vs_mark | 436 | -3.1428 | 0.0000 | -0.1054 | 3.0328 | 12.4 |
| A | adverse | SL | mark_vs_threshold | 199 | 0.0000 | 3.4356 | 6.0077 | 19.3 | 40.0 |
| A | adverse | SL | fill_vs_threshold | 199 | 0.2793 | 3.7881 | 7.0187 | 25.5 | 40.3 |
| A | adverse | SL | fill_vs_mark | 199 | -1.3047 | 0.1404 | 1.0105 | 8.5185 | 14.4 |
| A | adverse | TP | mark_vs_threshold | 436 | -31.0 | -3.3200 | -7.0084 | -0.1399 | 0.0000 |
| A | adverse | TP | fill_vs_threshold | 436 | -29.8 | -3.4004 | -7.0518 | 0.1333 | 7.2014 |
| A | adverse | TP | fill_vs_mark | 436 | -2.8977 | 0.0000 | -0.0433 | 3.0328 | 12.4 |
| B | central | SL | mark_vs_threshold | 344 | 0.3183 | 4.0786 | 7.4136 | 22.0 | 65.0 |
| B | central | SL | fill_vs_threshold | 344 | -2.0293 | 4.7636 | 7.7034 | 23.2 | 63.0 |
| B | central | SL | fill_vs_mark | 344 | -3.7588 | 0.1677 | 0.2893 | 5.4659 | 19.6 |
| B | central | TP | mark_vs_threshold | 570 | -20.0 | -3.5918 | -5.9948 | -0.1477 | 0.0000 |
| B | central | TP | fill_vs_threshold | 570 | -21.8 | -3.7609 | -6.3043 | 0.1539 | 3.4296 |
| B | central | TP | fill_vs_mark | 570 | -3.0773 | 0.0000 | -0.3095 | 1.8328 | 6.0222 |
| B | adverse | SL | mark_vs_threshold | 347 | 0.3203 | 4.0786 | 7.3854 | 21.9 | 65.0 |
| B | adverse | SL | fill_vs_threshold | 347 | -2.0142 | 4.7636 | 7.7350 | 23.2 | 63.0 |
| B | adverse | SL | fill_vs_mark | 347 | -3.7588 | 0.1677 | 0.3490 | 5.4586 | 19.6 |
| B | adverse | TP | mark_vs_threshold | 573 | -20.0 | -3.6023 | -5.9996 | -0.1496 | -0.0000 |
| B | adverse | TP | fill_vs_threshold | 573 | -21.6 | -3.7502 | -6.2254 | 0.1612 | 3.4296 |
| B | adverse | TP | fill_vs_mark | 573 | -2.9512 | 0.0000 | -0.2257 | 1.8617 | 6.0222 |
| C | central | SL | mark_vs_threshold | 65 | 0.2239 | 5.3247 | 8.2678 | 40.2 | 43.1 |
| C | central | SL | fill_vs_threshold | 65 | -0.3790 | 5.0660 | 9.1150 | 42.9 | 45.9 |
| C | central | SL | fill_vs_mark | 65 | -1.4094 | 0.0000 | 0.8472 | 6.0653 | 6.0653 |
| C | central | TP | mark_vs_threshold | 105 | -16.5 | -2.6734 | -5.0334 | -0.3140 | 0.0000 |
| C | central | TP | fill_vs_threshold | 105 | -15.8 | -2.6353 | -5.0817 | 0.2506 | 1.2673 |
| C | central | TP | fill_vs_mark | 105 | -2.5944 | 0.1553 | -0.0483 | 1.6730 | 2.6770 |
| C | adverse | SL | mark_vs_threshold | 65 | 0.2239 | 5.3247 | 8.2678 | 40.2 | 43.1 |
| C | adverse | SL | fill_vs_threshold | 65 | -0.3790 | 5.0660 | 9.1150 | 42.9 | 45.9 |
| C | adverse | SL | fill_vs_mark | 65 | -1.4094 | 0.0000 | 0.8472 | 6.0653 | 6.0653 |
| C | adverse | TP | mark_vs_threshold | 105 | -16.5 | -2.6734 | -5.0334 | -0.3140 | 0.0000 |
| C | adverse | TP | fill_vs_threshold | 105 | -15.8 | -2.6353 | -5.0757 | 0.2506 | 1.2673 |
| C | adverse | TP | fill_vs_mark | 105 | -2.5944 | 0.1553 | -0.0423 | 1.6730 | 2.9919 |


## Orders (order element)

| period | variant | orders | filled | median USD | p95 USD | max USD | > 4000 USD | reversals | reversals filled | MARGIN rejects |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | central | 12674 | 12000 | 99.9 | 3,999.3 | 4,164.9 | 75 | 8 | 8 | 0 |
| A | adverse | 12662 | 11988 | 99.9 | 3,999.3 | 4,164.9 | 75 | 8 | 8 | 0 |
| B | central | 8026 | 7279 | 99.4 | 3,999.6 | 6,629.2 | 112 | 16 | 16 | 0 |
| B | adverse | 8034 | 7286 | 99.4 | 3,999.6 | 6,629.2 | 111 | 16 | 16 | 0 |
| C | central | 6337 | 6226 | 267.8 | 3,999.4 | 4,103.3 | 19 | 4 | 4 | 0 |
| C | adverse | 6335 | 6224 | 267.8 | 3,999.4 | 4,103.3 | 19 | 4 | 4 | 0 |


## Depth and data limits

| period | variant | filled BTC | unverified depth BTC | missing depth BTC | data-limited steps | stale-depth steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | central | 118.0 | 5.7875 | 0.0000 | 0 | 0 |
| A | adverse | 118.0 | 6.0898 | 0.0247 | 0 | 0 |
| B | central | 90.1 | 3.4261 | 0.0000 | 0 | 0 |
| B | adverse | 90.3 | 3.8619 | 0.0035 | 0 | 0 |
| C | central | 79.6 | 0.4576 | 0.0000 | 0 | 0 |
| C | adverse | 79.6 | 0.4649 | 0.0000 | 0 | 0 |


## Action mix (order element index; 0 noop, 1 close, 2-5 buy 0.1/0.25/0.5/1, 6-9 sell)

| period | variant | o0 | o2 | o3 | o4 | o5 | o6 | o7 | o8 | o9 | in position | SL active | TP active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | central | 0.9587 | 0.0007 | 0.0046 | 0.0001 | 0.0001 | 0.0052 | 0.0101 | 0.0048 | 0.0156 | 0.9655 | 0.7291 | 0.8944 |
| A | adverse | 0.9588 | 0.0007 | 0.0046 | 0.0001 | 0.0001 | 0.0052 | 0.0101 | 0.0048 | 0.0157 | 0.9655 | 0.7292 | 0.8944 |
| B | central | 0.9476 | 0.0013 | 0.0085 | 0.0002 | 0.0000 | 0.0121 | 0.0080 | 0.0033 | 0.0189 | 0.9404 | 0.7571 | 0.8755 |
| B | adverse | 0.9476 | 0.0013 | 0.0086 | 0.0002 | 0.0000 | 0.0121 | 0.0080 | 0.0033 | 0.0189 | 0.9404 | 0.7569 | 0.8754 |
| C | central | 0.9587 | 0.0003 | 0.0020 | 0.0001 | 0.0001 | 0.0031 | 0.0138 | 0.0070 | 0.0149 | 0.9685 | 0.7440 | 0.8937 |
| C | adverse | 0.9587 | 0.0003 | 0.0020 | 0.0001 | 0.0001 | 0.0031 | 0.0138 | 0.0070 | 0.0149 | 0.9685 | 0.7439 | 0.8937 |


## Paired adverse - central

| period | adverse - central PnL | ci95 lo | ci95 hi | d move | d exec | d fees | d funding |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | -0.0008 | -0.0049 | 0.0041 | 0.0017 | -0.0025 | 0.0001 | 0.0000 |
| B | 0.0170 | -0.0066 | 0.0598 | 0.0254 | -0.0069 | 0.0014 | -0.0000 |
| C | 0.0004 | -0.0013 | 0.0031 | 0.0012 | -0.0009 | -0.0001 | -0.0000 |

