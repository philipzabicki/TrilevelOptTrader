### btc_20260623_9d (adjacent after training)

| variant | episodes | PnL / ep. | BTC move | exec vs mark | fees | funding | bad debt | residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| central | 1024 | -0.1048 | -0.0490 | 0.0234 | -0.0788 | -0.0004 | 0.0000 | 0.0000 |
| adverse | 1024 | -0.0851 | -0.0305 | 0.0242 | -0.0785 | -0.0004 | 0.0000 | 0.0000 |
| simple | 1024 | -0.0136 | 0.0424 | 0.0202 | -0.0756 | -0.0005 | 0.0000 | -0.0000 |


| variant | orders | steps | fill steps | fill USD | taker exec USD | taker fees USD | unverified depth BTC | missing depth BTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| central | <= large | 59329 | 504 | 78,572.34 | -1.2490 | 35.36 | 0.0000 | 0.0000 |
| central | > large | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| adverse | <= large | 59326 | 495 | 77,254.76 | -1.2951 | 34.76 | 0.0000 | 0.0000 |
| adverse | > large | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| simple | <= large | 59114 | 106 | 36,600.07 | -1.4799 | 16.47 | 0.0000 | 0.0000 |
| simple | > large | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |


| variant | maker fills | maker USD | share of turnover | maker exec USD | maker fees USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| central | 4859 | 302,341.30 | 0.7937 | 25.23 | 45.35 |
| adverse | 5077 | 303,896.02 | 0.7973 | 26.11 | 45.58 |
| simple | 15137 | 406,477.46 | 0.9174 | 22.16 | 60.97 |


| variant | reversal orders | filled | MARGIN rejects | fill USD | taker exec USD | taker fees USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| central | 23 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| adverse | 22 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| simple | 13 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |


| variant | noop | cancel_all | close | gtc | alo | ioc | lev 1 | lev 2 | lev 3 | lev 5 | lev 10 | lev 20 | lev 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| central | 0.0226 | 0.0098 | 0.0000 | 0.0248 | 0.3460 | 0.5969 | 0.3450 | 0.0878 | 0.2823 | 0.1252 | 0.1125 | 0.0461 | 0.0010 |
| adverse | 0.0225 | 0.0099 | 0.0000 | 0.0246 | 0.3402 | 0.6028 | 0.3457 | 0.0886 | 0.2826 | 0.1264 | 0.1096 | 0.0461 | 0.0010 |
| simple | 0.0147 | 0.0213 | 0.0000 | 0.0177 | 0.1598 | 0.7866 | 0.3783 | 0.0656 | 0.3323 | 0.0808 | 0.1096 | 0.0324 | 0.0010 |


| comparison | mean PnL diff | ci95 lo | ci95 hi | exec diff | fees diff | move diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adverse_minus_central | 0.0196 | -0.0089 | 0.0498 | 0.0008 | -0.0004 | 0.0185 |
| simple_minus_central | 0.0912 | -0.0233 | 0.2145 | -0.0032 | -0.0032 | 0.0914 |


### btc_20260709_14d (later, July replay window)

| variant | episodes | PnL / ep. | BTC move | exec vs mark | fees | funding | bad debt | residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| central | 1024 | -0.0681 | -0.0013 | 0.0221 | -0.0895 | 0.0006 | 0.0000 | -0.0000 |
| adverse | 1024 | -0.0672 | -0.0005 | 0.0221 | -0.0894 | 0.0006 | 0.0000 | 0.0000 |
| simple | 1024 | -0.1204 | -0.0376 | 0.0209 | -0.1043 | 0.0006 | 0.0000 | 0.0000 |


| variant | orders | steps | fill steps | fill USD | taker exec USD | taker fees USD | unverified depth BTC | missing depth BTC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| central | <= large | 56415 | 1516 | 79,182.84 | -0.2078 | 35.63 | 0.0000 | 0.0000 |
| central | > large | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| adverse | <= large | 56399 | 1517 | 78,759.92 | -0.1473 | 35.44 | 0.0000 | 0.0000 |
| adverse | > large | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| simple | <= large | 53016 | 106 | 19,516.05 | -0.3022 | 8.7822 | 0.0000 | 0.0000 |
| simple | > large | 0 | 0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |


| variant | maker fills | maker USD | share of turnover | maker exec USD | maker fees USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| central | 3402 | 373,560.97 | 0.8251 | 22.83 | 56.03 |
| adverse | 3447 | 374,080.77 | 0.8261 | 22.80 | 56.11 |
| simple | 22828 | 653,495.21 | 0.9710 | 21.73 | 98.02 |


| variant | reversal orders | filled | MARGIN rejects | fill USD | taker exec USD | taker fees USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| central | 2 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| adverse | 2 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |
| simple | 3 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |


| variant | noop | cancel_all | close | gtc | alo | ioc | lev 1 | lev 2 | lev 3 | lev 5 | lev 10 | lev 20 | lev 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| central | 0.0695 | 0.0098 | 0.0000 | 0.0362 | 0.4668 | 0.4176 | 0.3847 | 0.1982 | 0.1563 | 0.0673 | 0.0780 | 0.1109 | 0.0046 |
| adverse | 0.0695 | 0.0101 | 0.0000 | 0.0363 | 0.4639 | 0.4201 | 0.3871 | 0.1979 | 0.1552 | 0.0663 | 0.0780 | 0.1109 | 0.0046 |
| simple | 0.0886 | 0.0463 | 0.0000 | 0.0498 | 0.2811 | 0.5342 | 0.4146 | 0.2130 | 0.1578 | 0.0548 | 0.0711 | 0.0820 | 0.0067 |


| comparison | mean PnL diff | ci95 lo | ci95 hi | exec diff | fees diff | move diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adverse_minus_central | 0.0009 | -0.0016 | 0.0040 | 0.0000 | -0.0001 | 0.0008 |
| simple_minus_central | -0.0522 | -0.1166 | 0.0080 | -0.0012 | 0.0148 | -0.0363 |

