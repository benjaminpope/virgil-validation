# Data attribution

Some results in this repository and on its documentation site are derived
from data that other people published. This file records where those data
come from and the terms that apply to them. The data files themselves are
never committed, with one named exception (next section).

## Exception: the IM Lup subsample (ALMA)

`data/alma_imlup/subsample_1000/` is committed, by Ben Pope's decision of 2026-11-09. It is a 2.5 MB derived
subsample (every 1000th row of each of the 26 spectral windows, 42,424 visibilities with their uv coordinates and
weights; no images, no raw measurement set), kept so that CI can run the MPoL objective check
(`tests/test_alma_mpol.py`). The 1.9 GB measurement set itself is never committed.

- **Source.** The ALMA Science Archive, public data on IM Lup, calibrated and reduced for DSHARP (Andrews et al. 2018,
  ApJ 869, L41).
- **ALMA project codes.** 2013.1.00226.S, 2013.1.00694.S, 2013.1.00798.S and 2016.1.00484.L.
- **Acknowledgement** (the standard ALMA text; no other ALMA acknowledgement is used in this repository). This work
  makes use of the following ALMA data: ADS/JAO.ALMA#2013.1.00226.S, ADS/JAO.ALMA#2013.1.00694.S,
  ADS/JAO.ALMA#2013.1.00798.S and ADS/JAO.ALMA#2016.1.00484.L. ALMA is a partnership of ESO (representing its member
  states), NSF (USA) and NINS (Japan), together with NRC (Canada), MOST and ASIAA (Taiwan), and KASI (Republic of
  Korea), in cooperation with the Republic of Chile. The Joint ALMA Observatory is operated by ESO, AUI/NRAO and NAOJ.

## JMMC OiDB

Calibrated OIFITS files from the JMMC Optical interferometry DataBase
([OiDB](https://oidb.jmmc.fr)) are used under its terms of use
(<https://oidb.jmmc.fr/doc.html>, sections 2, 3 and 9):

- **Licence.** The portal and its contents are under the Creative Commons
  [Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  licence (CC BY-NC-SA 4.0). Figures and numbers derived from OiDB data
  carry the same licence and the attributions below. They are used for
  public astronomical research only.
- **Published data (calibration level L3).** We thank the dataPI (the first
  author of the paper) and cite the original paper.
- **Unpublished data (calibration level L2).** We contact the dataPI before
  presenting any work that uses the data, and record the agreed citation,
  acknowledgement or collaboration policy here. Results from an L2
  collection are not published until that has happened.
- **Acknowledgement.** This research has made use of the Jean-Marie
  Mariotti Center OiDB service, available at <http://oidb.jmmc.fr>.

### Collections

Entries are filled in as each collection is fetched and checked (Stage O0
of `design/plan_oidb.md`); `oidb/manifest.yml` holds the same fields in
machine-readable form.

| Collection id | Data | Level | dataPI | Paper | Terms met |
|---|---|---|---|---|---|
| `782185b2-0727-42b0-a185-b2072732b047` | Gl 229 Ba-Bb, GRAVITY (O1) | L3 | XUAN | Nature 634, 1070, doi:10.1038/s41586-024-08064-x | not yet (thank dataPI, cite paper when used) |
| `696baf06-6c3c-424d-abaf-066c3c324d99` | HR 6819, GRAVITY dynamical masses (binary + Be disk: not clean) (O1) | L3 | Robert Klement | A&A 694, A208, doi:10.1051/0004-6361/202453248 | not yet (thank dataPI, cite paper when used) |
| `647a22a9-5047-4220-ba22-a95047022072` | CHARA/MIRC-X imaging workshop 2023 data (iota Peg, sigma Ori) (O1) | L2 | Gail Schaefer | none (references: Anugu+2020, Schaefer+2016) | cleared by Ben Pope for reduction and display, 2026-10-13; the dataPI contact (who, when, what agreed) is not recorded: add it here; credit the CHARA imaging workshop 2023 data (dataPI Gail Schaefer) |
| `fac164e1-d9d0-4500-8164-e1d9d0450099` | iota Peg, MIRC-X (O1) | L3 | Narsireddy Anugu | AJ 160, 158, doi:10.3847/1538-3881/aba957 | not yet (thank dataPI, cite paper when used) |
| `bda75673-61c6-49f0-a756-7361c699f0c4` | A-star companions, MIRC-X (De Furio+2022) (O1) | L3 | DE FURIO | ApJ 941, 118, doi:10.3847/1538-4357/aca1ad | not yet (thank dataPI, cite paper when used) |
| `f4afc4cd-fd31-40d3-afc4-cdfd3150d340` | HD 45166, GRAVITY (O1) | L3 | DESHMUKH | A&A 695, L20, doi:10.1051/0004-6361/202553692 | not yet (thank dataPI, cite paper when used) |
| `19f7e2cf-2a03-4bb2-b7e2-cf2a03bbb245` | pi1 Gru, PIONIER (O1) | L3 | Claudia Paladini | Nature 553, 310, doi:10.1038/nature25001 | not yet (thank dataPI, cite paper when used) |
| `1e9bab59-54c9-416d-9bab-5954c9416db7` | GG Tau Ab1-Ab2, PIONIER (O2) | L3 | Gaspard Duchene | A&A 686, A188, doi:10.1051/0004-6361/202348755 | not yet (thank dataPI, cite paper when used) |
| `J/A+A/586/A35` | TZ For, PIONIER (O2) | L3 | Gallenne A. | A&A 586, A35, doi:10.1051/0004-6361/201526764 | not yet (thank dataPI, cite paper when used) |
| `371c145f-7889-47d5-9c14-5f7889c7d510` | theta1 Ori C, AMBER (O2) | L3 | KRAUS | A&A 497, 195, doi:10.1051/0004-6361/200810368 | not yet (thank dataPI, cite paper when used) |
| `45840351-f65e-446c-8403-51f65e546c16` | HD 174881, CHARA (O2) | L3 | John Monnier | ApJ 977, 43, doi:10.3847/1538-4357/ad8dcc | not yet (thank dataPI, cite paper when used) |
| `337cfbf7-5327-4875-bcfb-f753270875d0` | Polaris Aa-Ab, MIRC/MIRC-X (O2) | L3 | Gail Schaefer | ApJ 971, 190, doi:10.3847/1538-4357/ad5e7a | not yet (thank dataPI, cite paper when used) |
| `J/A+A/597/A137` | alpha Cen A, B and HD 123999, PIONIER (O2) | L3 | Kervella P. | A&A 597, A137, doi:10.1051/0004-6361/201629505 | not yet (thank dataPI, cite paper when used) |
| `855397ef-dca8-4125-9397-efdca851259d` | kappa Tuc A, MATISSE + GRAVITY (hot dust: not clean) (O2) | L3 | Thomas Stuber | AJ 171, 1, doi:10.3847/1538-3881/adfe66 | not yet (thank dataPI, cite paper when used) |
| `534fbba6-b715-4b41-9278-b6bd0de9f674` | gamma2 Vel, AMBER (wind collision: not clean) (O2) | L3 | Florentin Millour | MNRAS 468, 2655, doi:10.1093/mnras/stx588 | not yet (thank dataPI, cite paper when used) |
| `J/A+A/536/A55` | SS Lep, AMBER + PIONIER (Roche-lobe overflow: not clean) (O2) | L3 | Blind N. | A&A 536, A55, doi:10.1051/0004-6361/201118036 | not yet (thank dataPI, cite paper when used) |

## ESO Science Archive, Phase 3 products

The GRAVITY and PIONIER OIFITS of the Track B orbit targets (`oidb/trackb/`, `scripts/build_trackb_targets.py`) are public
Phase 3 data products from the [ESO Science Archive](https://archive.eso.org), used unchanged and not committed. Each
record lists every file's `dp_id`, programme, release date and SHA-256. ESO's data-use
terms apply (see the archive's pages): publications using these data must acknowledge
that they are based on observations collected at the European Southern Observatory under the programme IDs listed in the
records, and cite the original papers (Gallenne et al. 2023, 2019; Rowan et al. 2026). Published orbits are used for
comparison only.

## Post-AGB discs: VLTI/PIONIER (ESO 1103.D-0797) and De Prins et al. (2026)

Used by `docs/imaging/postagb.md` to compare virgil's image reconstructions
with published ones. Scripts: `scripts/postagb_data.py`,
`scripts/postagb_literature.py`, `scripts/postagb_imaging.py`.

| Item | Source | Terms and permission |
|---|---|---|
| VLTI/PIONIER Phase 3 OIFITS, ESO programme 1103.D-0797 (INSPIRING large programme, PI Jacques Kluska), nine targets, eight of them on the page | ESO Science Archive (`ivoa.ObsCore`, collections `PIONIER` and `INSPIRING`), public; fetched to `~/data/postagb_pionier/`, never committed | ESO data-use terms: based on observations collected at the European Southern Observatory under programme 1103.D-0797; cite De Prins et al. (2026). `postagb_data.py check` confirms the archive files are the same exposures (MJD, baselines, wavelengths) as the reduced copy used earlier |
| De Prins et al. 2026, *VLTI/PIONIER imaging of post-AGB binaries. An INSPIRING hunt for inner rim substructures in circumbinary discs*, A&A, arXiv:2605.13445v2 | Figures 2 to 6, 14 and 15 (Appendix D) reproduced from the arXiv version in `docs/imaging/postagb/literature/` | Reproduced with the authors' permission. Ben Pope confirmed (2026-10-16) that figures from arXiv versions of papers co-authored by Toon De Prins, Devika Kamath (MQ) or Leuven/Macquarie colleagues may be shown. Each caption carries the arXiv ID and figure number |
| ORGANIC image reconstructions and observation logs for De Prins et al. 2026, Zenodo record [10.5281/zenodo.20155600](https://doi.org/10.5281/zenodo.20155600) (version 10.5281/zenodo.22839953) | Zenodo, CC-BY-4.0; fetched to `~/data/postagb_pionier/literature/`; only derived arrays and figures are committed | CC-BY-4.0: credit T. De Prins, A. Corporaal, J. Kluska, D. Kamath, H. Van Winckel et al. The images were made by Toon De Prins and his supervisors, who cleared their use (Ben Pope, 2026-10-16) |
| PIONIER OIFITS of IRAS 08544-4431, ESO programme 094.D-0865 (PI Michel Hillen), nights 2015-01-21, 2015-01-24 and 2015-02-23 (27 observing blocks) | The authors' reduced copy (`pndrs`), kept in `~/code/nuHor/data/ep1/{A,B}`; ESO has no Phase 3 products for this programme; never committed | Based on observations collected at the European Southern Observatory under programme 094.D-0865; cite Hillen et al. (2016). Data are shown only as derived images and fits |
| Hillen et al. 2016, *Imaging the dust sublimation front of a circumbinary disc*, A&A 588, L1, arXiv:1603.03023 | Figure 4 (upper panel), a raster in the arXiv source, in `docs/imaging/postagb/literature/` with an array recovered from its colour bar | Reproduced from the arXiv version. Ben Pope cleared it (2026-10-16) because Devika Kamath (Macquarie University) is a co-author, and she gives permission for any paper she co-authored. The caption carries the arXiv ID and figure number |

## M87*: Event Horizon Telescope data and Lai et al. (2026) products

Used by the M87* replication (`design/m87_replication.md`, `scripts/setup_m87.sh`). Nothing is committed: the files
live in `$M87_DATA` (default `~/data/m87_eht/`).

- **EHT data products** 2019-D01-01 (2017 M87*, <https://github.com/eventhorizontelescope/2019-D01-01>, commit
  27ae76aacb9067a83388395c3826012b97aac371), 2024-D01-01 (2018 M87*, <https://github.com/eventhorizontelescope/2024-D01-01>,
  commit fda41da417419fd9b54505ea3fa70a8cf6fb60ec) and 2026-D01-01 (2018 and 2021 polarimetric, CyVerse Data Commons,
  not fetched by script). Released by the Event Horizon Telescope Collaboration; the data files are public domain
  (ODC-PDDL 1.0, each repository's LICENSE.txt; its scripts are GPL-3 and not used). Results derived from them cite EHT Collaboration 2019 (ApJL 875, L1–L6), 2024 (A&A 681, A79) and 2025
  (A&A 704, A91), and the release.
- **Lai et al. (2026) products** (MIT licence, copyright the authors): GenDIReCT v1.1.0-paperM87
  (doi:10.5281/zenodo.22764433; md5 764aae1d4ed17b24fdcef7b3c5883037), whose `results/*_225_sample.npy` reconstructions
  and post-processed UVFITS (`uvfits/`, the three fiducial days) we use; BASIS v0.1.0 (doi:10.5281/zenodo.21090230; md5
  32aab34893130a467b15bedae3973c95); ClosureInvariants v1.0.0 (doi:10.5281/zenodo.15524509; md5
  a2780931ea0e4ad18ad5ac7426bbecfe). Their code runs only in `.venv-basis` through `src/external_bridge/` workers and is
  not copied into this repository. Cite Lai, Thyagarajan, Wong & Diakogiannis 2026, Nature 659, 317, and the Zenodo
  records.

## DSHARP and ALMA HL Tau: public ALMA images and measurement sets

Used by `docs/imaging/dsharp.md`. Scripts: `scripts/dsharp_fetch.py`, `scripts/dsharp_hltau_applycal.py`,
`scripts/dsharp_ms_info.py`, `scripts/dsharp_fit.py`, `scripts/dsharp_compare.py`; code in
`src/crosscheck/dsharp.py`.

Nothing from these releases is committed except `data/dsharp/checksums.json`, the SHA-256 of each downloaded tarball.
The measurement sets (0.7 to 1.9 GB each) and the released images are fetched to `~/data/dsharp/` (and, for the
fits, to /fred on the cluster) and never enter the repository. The archive publishes no checksums, so they are
recorded on the first fetch and verified on every later one (trust on first use).

| Item | Source | Terms and acknowledgement |
|---|---|---|
| DSHARP continuum measurement sets (self-calibrated; `CORRECTED_DATA`) and fiducial CLEAN images of IM Lup, HD 163296, RU Lup and AS 209 | ALMA large programme 2016.1.00484.L (with the earlier per-target programmes), <https://almascience.eso.org/almadata/lp/DSHARP> | The release states no licence. Cite Andrews et al. 2018, ApJ 869, L41 (DSHARP I). The images are used as the comparison, with the released beam, and are not redistributed here |
| HL Tau 2014 Long Baseline Campaign science verification: Band 6 and Band 7 calibrated measurement sets (`HLTau_B6cont.calavg`, `HLTau_B7cont.calavg`), the self-calibration tables and the released images | ALMA science verification data, <https://almascience.eso.org/almadata/sciver> | ADS/JAO.ALMA#2011.0.00015.SV. Cite ALMA Partnership et al. 2015, ApJ 808, L3; authors from North America add the NRAO acknowledgement for ALMA data |

The standard ALMA acknowledgement used elsewhere in this file applies, with the project codes above.
