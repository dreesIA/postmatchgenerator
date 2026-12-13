"""
Make a folder of match reports for a team's season: one PDF per match, with the Full Report
as the first page and the phase-by-phase report after it.

Matches are read from the bundled snapshots when available (see build_snapshots.py), else
from the live feed.

Usage:
    python build_team_reports.py --season <tournament ID> --team "<team name>" [--out <folder>]

The team name is spelled as the feed spells it, e.g. "Greenville Triumph" or "Chattanooga".
"""

import argparse
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from opta_api import OptaAPI
from match_overview import MatchOverview
from phase_report import FullPhaseReport

FINISHED_STATUSES = {'Played', 'Awarded'}


def file_name(info, stage) -> str:
    """e.g. '2026-03-14 Greenville Triumph 1-2 Chattanooga Red Wolves.pdf', so files sort by date"""
    name = (f"{info.date[:10]} {info.home_team_name} {info.home_score}-{info.away_score} "
            f"{info.away_team_name}")
    if info.home_pens is not None:
        name += f" ({info.home_pens}-{info.away_pens} pens)"
    if isinstance(stage, str) and stage != 'Regular Season':
        name += f" ({stage})"
    return re.sub(r'[/\\:*?"<>|]', '-', name) + '.pdf'


def main():
    parser = argparse.ArgumentParser(description="One PDF per match for a team's season")
    parser.add_argument('--season', required=True, metavar='TOURNAMENT_ID',
                        help="Tournament calendar ID, as for build_snapshots.py")
    parser.add_argument('--team', required=True, help="Team name as the feed spells it")
    parser.add_argument('--out', help="Folder for the PDFs (default: '<team> - <season>')")
    args = parser.parse_args()

    api = OptaAPI()
    matches = api.get_matches_by_tournament(args.season)
    team_names = {c['name'] for cs in matches['matchInfo.contestant'] for c in cs}
    if args.team not in team_names:
        sys.exit(f"No team called '{args.team}' in this season. Teams: {', '.join(sorted(team_names))}")

    season = (f"{matches['matchInfo.competition.name'].iloc[0]} "
              f"{matches['matchInfo.tournamentCalendar.name'].iloc[0]}")
    out = Path(args.out or f"{args.team} - {season}")
    out.mkdir(parents=True, exist_ok=True)

    played = matches[matches['liveData.matchDetails.matchStatus'].isin(FINISHED_STATUSES)]
    team = played[played['matchInfo.contestant'].apply(
        lambda cs: any(c['name'] == args.team for c in cs))].sort_values('matchInfo.date')
    print(f"{args.team}, {season}: {len(team)} finished matches", flush=True)

    made, skipped = 0, []
    for i, (_, match) in enumerate(team.iterrows(), 1):
        start = time.time()
        events, info = api.get_match_events(match['matchInfo.id'])
        if len(events) == 0:
            skipped.append(match['matchInfo.id'])
            continue
        stats = api.get_match_stats(match['matchInfo.id'])

        figures = [MatchOverview(events, info, stats).generate()]
        figures += FullPhaseReport(events, info, stats).generate_all_pages()

        path = out / file_name(info, match.get('matchInfo.stage.name'))
        title = (f"{info.home_team_name} {info.home_score}-{info.away_score} "
                 f"{info.away_team_name}, {info.date[:10]}")
        with PdfPages(path, metadata={'Title': title}) as pdf:
            for fig in figures:
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)
            pages = pdf.get_pagecount()

        made += 1
        print(f"  {i}/{len(team)} {path.name}: {pages} pages, {path.stat().st_size // 1024} KB, "
              f"{time.time() - start:.1f}s", flush=True)

    print(f"Done: {made} PDFs in {out}", flush=True)
    if skipped:
        print(f"No event data for {len(skipped)}: {', '.join(skipped)}", flush=True)


if __name__ == '__main__':
    main()
