# Meta-study dziewięciu foldów v3

Ukończone/przyznane pełne oceny: 10/10.
Etap startowy obejmuje 10 nowych ocen. Całe wyszukiwanie pozostaje otwarte.
Strojenie na developmencie; te same walidacje służą do wspólnego ES po J i oceny ekonomicznej.
Dziewięć osobnych rachunków od FLAT / 10 000 USDC, mtm_v2; bez refitu i holdoutu.

| Pozycja | Trial | Pochodzenie | Y | Geometryczny średni zwrot | Epoka | Dodatnie foldy | Najgorszy fold |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | t05 | random | -0.381245279476 | -31.6990% | 4 | 0/9 | 4 |
| 2 | t04 | pilot_recomputed | -0.392729573321 | -32.4789% | 1 | 0/9 | 7 |
| 3 | t00 | pilot_recomputed | -0.424487436517 | -34.5895% | 6 | 0/9 | 4 |
| 4 | t01 | pilot_recomputed | -0.447627046107 | -36.0857% | 3 | 0/9 | 4 |
| 5 | t02 | pilot_recomputed | -0.465011688723 | -37.1872% | 1 | 0/9 | 4 |
| 6 | t03 | pilot_recomputed | -0.594522026616 | -44.8174% | 4 | 0/9 | 4 |
| 7 | t08 | random | -1.0464274648 | -64.8810% | 1 | 0/9 | 4 |
| 8 | t09 | random | -1.09094295139 | -66.4100% | 1 | 0/9 | 4 |
| 9 | t07 | random | -1.34189920387 | -73.8651% | 1 | 0/9 | 6 |
| 10 | t06 | random | -1.97176661916 | -86.0789% | 1 | 0/9 | 6 |

## Kalendarz UTC

| Fold | Trening | Walidacja |
| --- | --- | --- |
| 0 | 2025-04-21T10:48:00Z → 2025-10-05T00:00:00Z | 2025-10-05T00:00:00Z → 2025-11-04T00:00:00Z |
| 1 | 2025-04-21T10:48:00Z → 2025-11-04T00:00:00Z | 2025-11-04T00:00:00Z → 2025-12-04T00:00:00Z |
| 2 | 2025-04-21T10:48:00Z → 2025-12-04T00:00:00Z | 2025-12-04T00:00:00Z → 2026-01-03T00:00:00Z |
| 3 | 2025-04-21T10:48:00Z → 2026-01-03T00:00:00Z | 2026-01-03T00:00:00Z → 2026-02-02T00:00:00Z |
| 4 | 2025-04-21T10:48:00Z → 2026-02-02T00:00:00Z | 2026-02-02T00:00:00Z → 2026-03-04T00:00:00Z |
| 5 | 2025-04-21T10:48:00Z → 2026-03-04T00:00:00Z | 2026-03-04T00:00:00Z → 2026-04-03T00:00:00Z |
| 6 | 2025-04-21T10:48:00Z → 2026-04-03T00:00:00Z | 2026-04-03T00:00:00Z → 2026-05-03T00:00:00Z |
| 7 | 2025-04-21T10:48:00Z → 2026-05-03T00:00:00Z | 2026-05-03T00:00:00Z → 2026-06-02T00:00:00Z |
| 8 | 2025-04-21T10:48:00Z → 2026-06-02T00:00:00Z | 2026-06-02T00:00:00Z → 2026-07-02T00:00:00Z |

## Budżet generatorów

{'RP': 21, 'VP': 39, 'ADX': 76, 'MACD': 121, 'CHAIKIN': 143, 'KC': 146, 'BB': 145, 'STOCH': 156, 'MA': 177}
Dwa sekwencyjne przejścia, po 1024 poprawne unikalne oceny; 2048 na trial Oracle’a.

## Wyniki foldów

Zwroty dotyczą osobnych rachunków; średnia geometryczna nie jest PnL jednego rachunku.

- t05: parametry `{'f_mode': 'finite', 'f': 0.7281765728006747, 'f_hex': '0x1.74d38f4bc8d67p-1', 'h_min': 140, 'tau': 0.0017384748823921017, 'tau_hex': '0x1.c7bb130f25825p-10', 'W': 42}`; zwroty foldów `[-0.23411709494261768, -0.14712091421164786, -0.21384881194098526, -0.3396790516785353, -0.44437217633540005, -0.3691306889528593, -0.30508860865440535, -0.40387408418449, -0.3430327832906799]`; suma PnL dziewięciu osobnych rachunków -28002.64 USDC.
- t04: parametry `{'f_mode': 'finite', 'f': 0.39508204916524614, 'f_hex': '0x1.949063819b07ap-2', 'h_min': 131, 'tau': 0.005625717783123274, 'tau_hex': '0x1.70afe1e52158dp-8', 'W': 12}`; zwroty foldów `[-0.3155805189744233, -0.2727185311906748, -0.30993186087447966, -0.3595195590699555, -0.33403962091175454, -0.31306744478423054, -0.2940990627907769, -0.43397482208506033, -0.2745747148050366]`; suma PnL dziewięciu osobnych rachunków -29075.06 USDC.
- t00: parametry `{'f_mode': 'finite', 'f': 0.7038777862436769, 'f_hex': '0x1.6862ab50984e2p-1', 'h_min': 71, 'tau': 0.0032339125727862124, 'tau_hex': '0x1.a7e01979fa97fp-9', 'W': 12}`; zwroty foldów `[-0.3073163456183253, -0.1524371059414139, -0.2068081243055614, -0.43720261144426575, -0.4486264042493655, -0.3748213262840514, -0.3510700015968693, -0.4248063802756731, -0.3499783795018476]`; suma PnL dziewięciu osobnych rachunków -30530.67 USDC.
- t01: parametry `{'f_mode': 'finite', 'f': 0.7175050465749602, 'f_hex': '0x1.6f5cd24b82422p-1', 'h_min': 31, 'tau': 0.004189421620771455, 'tau_hex': '0x1.128ed4d9b1c39p-8', 'W': 23}`; zwroty foldów `[-0.16153276627093183, -0.2815246496146465, -0.21307883531807315, -0.4805140892188501, -0.5037250671273277, -0.3997067339669458, -0.24801626057427706, -0.4329130112744317, -0.4311005891442965]`; suma PnL dziewięciu osobnych rachunków -31521.12 USDC.
- t02: parametry `{'f_mode': 'finite', 'f': 0.7066289289487989, 'f_hex': '0x1.69cb44587c35fp-1', 'h_min': 53, 'tau': 0.00491149579864576, 'tau_hex': '0x1.41e139d4624cdp-8', 'W': 20}`; zwroty foldów `[-0.3100853584642037, -0.26572469129973575, -0.20919289622603432, -0.44419910576167654, -0.4567863959956203, -0.3337971279318752, -0.42947299536045525, -0.4307462771508245, -0.4183943815592519]`; suma PnL dziewięciu osobnych rachunków -32983.99 USDC.
- t03: parametry `{'f_mode': 'finite', 'f': 0.7819606914294372, 'f_hex': '0x1.905d26d8e4daap-1', 'h_min': 18, 'tau': 0.0017179107542115383, 'tau_hex': '0x1.c2570a06f2b68p-10', 'W': 33}`; zwroty foldów `[-0.35485270890666176, -0.4031316617599554, -0.3287767841236049, -0.47148097344847606, -0.6830662974006383, -0.5279940531352911, -0.29851575554983156, -0.42572040986699045, -0.4236330530575778]`; suma PnL dziewięciu osobnych rachunków -39171.72 USDC.
- t08: parametry `{'f_mode': 'unlimited', 'f': None, 'f_hex': None, 'h_min': 224, 'tau': 0.00012660756545015815, 'tau_hex': '0x1.0983eb4c0f3c6p-13', 'W': 9}`; zwroty foldów `[-0.5514550178364652, -0.5889249666119043, -0.5895269245440523, -0.6519173818847336, -0.7130669854867937, -0.669003191202693, -0.7078161516313471, -0.669817423388481, -0.6633550248074795]`; suma PnL dziewięciu osobnych rachunków -58048.83 USDC.
- t09: parametry `{'f_mode': 'unlimited', 'f': None, 'f_hex': None, 'h_min': 193, 'tau': 0.00871937671984253, 'tau_hex': '0x1.1db76eed368e6p-7', 'W': 20}`; zwroty foldów `[-0.6098391399475341, -0.6367732955127491, -0.6794734226120895, -0.7227105195733403, -0.7528846400358038, -0.6945834236176596, -0.6848832285832249, -0.6105817389121657, -0.5333552563963162]`; suma PnL dziewięciu osobnych rachunków -59250.85 USDC.
- t07: parametry `{'f_mode': 'finite', 'f': 52.26317329715208, 'f_hex': '0x1.a21afa9a0396ep+5', 'h_min': 216, 'tau': 0.00024751901959927237, 'tau_hex': '0x1.038ae1825264cp-12', 'W': 36}`; zwroty foldów `[-0.7891413102613651, -0.6925404030671369, -0.6940705447122433, -0.7673805914682149, -0.6756950323026292, -0.7241742734850967, -0.804785712888821, -0.7453473082440203, -0.7227381066981009]`; suma PnL dziewięciu osobnych rachunków -66158.73 USDC.
- t06: parametry `{'f_mode': 'unlimited', 'f': None, 'f_hex': None, 'h_min': 68, 'tau': 0.003212544663350563, 'tau_hex': '0x1.a5131c8835158p-9', 'W': 48}`; zwroty foldów `[-0.8433855797812995, -0.8840687661789297, -0.866756588221742, -0.8071793935951912, -0.8808931719799394, -0.8462833767844855, -0.8864047666473978, -0.8752475377841301, -0.8377608669527287]`; suma PnL dziewięciu osobnych rachunków -77279.80 USDC.

Szczyt sumy RSS procesów: 7.161 GiB; VRAM całego urządzenia: 2901 MiB (łącznie z pulpitem/innymi aplikacjami; próbkowanie RSS 2 s, GPU 10 s).

Czas zapisanych sesji koordynatora: 10168.537 s (2.825 h).
Czasy wznowionych etapów i zakresy pomiarów w plikach poszczególnych prób.

Wznowienie przyznanego budżetu: `scripts/run_trilevel_ninefold.ps1`.
Dodatkowy budżet: `scripts/run_trilevel_ninefold.ps1 -Continue N` (N wymaga decyzji użytkownika).
Następna propozycja po wyczerpaniu budżetu pozostaje PENDING.
