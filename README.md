# Reading the ECB: A Daily Policy Stance Monitor by Speaker, Topic, and Meeting

Pedro Ramos Cervero

How hawkish is a new speech at the European Central Bank (ECB), compared with the speaker's own past and with the other members of the Executive Board? This project scores every speech and monetary policy press conference since January 2015 with published language models, and rebuilds one page every day.

**See the result:** <https://rmscrv.github.io/reading-the-ecb/>

## How it works

1. **Read** new speeches and press conferences on the ECB's website.
2. **Classify** each sentence as hawkish, dovish, or neutral.
3. **Score** the document: hawkish minus dovish sentences, divided by all sentences.
4. **Compare** the score with the speaker's past, other speakers, topics, and rate decisions.

No model is trained here. The model agrees with human labels only in part (macro F1 of .68 on ECB sentences), so single labels are often wrong. [docs/METHOD.md](docs/METHOD.md) explains the choices and the limits in a few pages.

## Folders

| Folder | Content |
|---|---|
| [`src/`](src/README.md) | The program |
| [`docs/METHOD.md`](docs/METHOD.md) | Methodology and references |
| [`validation/`](validation/README.md) | Two checks of the scores, with results |
| [`data/`](data/README.md) | The scores behind the website, and the database created by the program |
| `.github/` | The daily update of the website |
| `tests/` | Five offline tests of errors that would change scores silently |

## Set up

You need Python 3.11 or later and about 3 GB of free space. The models download on first use.

Windows (PowerShell):

```powershell
python -m venv "$HOME\.venvs\ecb-stance"
& "$HOME\.venvs\ecb-stance\Scripts\Activate.ps1"
pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv ~/.venvs/ecb-stance
source ~/.venvs/ecb-stance/bin/activate
pip install -r requirements.txt
```

## Use

```bash
python src/pipeline.py text "Inflation is too high."   # try the models on a sentence
python src/pipeline.py web                             # score what is new, starting from the saved scores
python src/pipeline.py history                         # your own database, with the full history since 2015
python src/pipeline.py update                          # score what is new, starting from your database
python -m pytest tests                                 # run the tests
```

`web` and `update` write the page to `dashboard/index.html`, a single file that opens in any browser. `web` is the quick start, because the saved scores are in this repository. The database is not, so run `history` once before `update`. The full history holds about 150,000 sentences. Expect it to take most of a day on a laptop without a graphics card (an estimate from a shorter run). Every document is saved when it is done, so you can stop and run the same command again to continue.

## Daily updates of the website

GitHub Actions runs [`update.yml`](.github/workflows/update.yml) every day at about 19:07 Paris time. It scores new documents, adds the scores to `data/history`, and publishes the page. After a failure, the last good page stays online, GitHub marks the run as failed, and the next run repeats the work. GitHub stops the schedule of a public repository after 60 days without activity; saved scores count as activity.

## Daily updates on Windows

This is a separate copy for your own computer. It has its own database and changes nothing on the website. The two use the same code and models, but small differences are possible, because each reads and scores new documents by itself.


`update.bat` runs one update and writes a log to `%USERPROFILE%\.venvs\ecb-stance\update.log`. To run it every day at 19:00, create a scheduled task from this folder:

```powershell
$action   = New-ScheduledTaskAction -Execute "$PWD\update.bat"
$trigger  = New-ScheduledTaskTrigger -Daily -At 19:00
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
            -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask "ECB stance" -Action $action -Trigger $trigger -Settings $settings
```

An update finds every document published since the last one, so a missed day is made up by the next run. When the ECB announces a change on its Executive Board, the page links to the press release for 90 days, and the log records it. The new member then appears on the page from the first day in office. The page warns the reader if its last check is more than 36 hours old.

## License and credits

The code is under the [MIT License](LICENSE). Texts, models, and labels made by others keep their own terms:

| Item | Terms |
|---|---|
| Speeches, press conferences, and rates | © European Central Bank, under the [ECB's conditions](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html). The scores are this project's own calculations. Speeches are not republished here, only quoted sentences with a link to the source |
| [CBSI-CentralBank-BERT](https://huggingface.co/brjoey/CBSI-CentralBank-BERT) (stance) | No license stated on its page. It is downloaded, not included here |
| [CentralBankRoBERTa](https://huggingface.co/Moritz-Pfeifer/CentralBankRoBERTa-agent-classifier) (group concerned), Pfeifer and Marohl (2023) | MIT |
| [ECB sentence labels](https://huggingface.co/datasets/gtfintechlab/european_central_bank) (validation only), Shah et al. (2025) | CC BY-NC-SA 4.0. They are downloaded, not included here |

This is an independent project. It is not affiliated with the European Central Bank and does not represent its views. Nothing here is investment advice. It was developed with AI assistance.
