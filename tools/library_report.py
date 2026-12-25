#!/usr/bin/env python3
"""Answers questions about Catan from the self-play library.

  .venv/bin/python tools/library_report.py [--library runs/library]

Reads the DuckDB views built by tools/library_tables.py and writes one JSON
file per question into <library>/report/: {"rows": [...], "meta": [...]},
where every row carries a `view` (which table of that question it belongs to)
and `meta` holds the exact SQL behind each view. Every number comes from complete games
between four copies of the same network, so seat and opening effects are not
skill differences.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RES = ["wood", "brick", "sheep", "wheat", "ore"]
RES_SQL = "['wood', 'brick', 'sheep', 'wheat', 'ore']"
DEV_SQL = "['knight', 'victory point', 'road building', 'year of plenty', 'monopoly']"
SEAT_SQL = "['1st', '2nd', '3rd', '4th']"


def standing(alias_vp: str) -> str:
    return (f"case when {alias_vp} = top_vp then 'leading' when {alias_vp} >= top_vp - 2 then 'within 2 VP' "
            f"else '3+ VP behind' end")


QUESTIONS: dict[str, dict[str, str]] = {
    "overview": {
        "summary": """
            select count(*) games, round(avg(turns), 1) avg_turns, median(turns) median_turns, round(avg(winner_vp), 2) winner_vp,
                   round((select count(*) from events where kind = 'offer') / count(*), 1) offers_per_game,
                   round((select count(*) from events where kind = 'trade') / count(*), 1) trades_per_game,
                   round((select count(*) from events where kind = 'bank_trade') / count(*), 1) bank_trades_per_game,
                   round((select count(*) from events where kind = 'buy_dev') / count(*), 1) dev_cards_per_game,
                   round((select count(*) from events where kind = 'roll' and a = 7) / count(*), 1) sevens_per_game,
                   round(avg(truncated) * 100, 2) unfinished_pct
            from games""",
        "length": "select (turns // 10) * 10 turns_from, count(*) games from games group by 1 order by 1",
    },
    "turn_order": {
        "seat": f"""
            select {SEAT_SQL}[seat + 1] seat, count(*) seats, round(avg(won) * 100, 2) win_pct,
                   round((avg(won) - 1.96 * sqrt(avg(won) * (1 - avg(won)) / count(*))) * 100, 2) win_low,
                   round((avg(won) + 1.96 * sqrt(avg(won) * (1 - avg(won)) / count(*))) * 100, 2) win_high,
                   round(avg(final_vp), 2) final_vp, round(avg(setup_pips), 2) opening_pips,
                   round(avg(opening_value) / 10.0, 1) network_opening_estimate_pct
            from seats group by seat order by seat""",
    },
    "vp_sources": {
        "sources": """
            select case when won = 1 then 'winners' else 'everyone else' end who, count(*) seats,
                   round(avg(vp_settlements), 2) settlements, round(avg(vp_cities), 2) cities,
                   round(avg(vp_longest_road), 2) longest_road, round(avg(vp_largest_army), 2) largest_army,
                   round(avg(vp_cards), 2) vp_cards, round(avg(final_vp), 2) total
            from seats group by 1 order by 1 desc""",
        "awards": """
            select * from (values
              ('Longest Road holder wins', (select round(avg(won) * 100, 1) from seats where vp_longest_road > 0)),
              ('Largest Army holder wins', (select round(avg(won) * 100, 1) from seats where vp_largest_army > 0)),
              ('Winners holding Longest Road', (select round(avg((vp_longest_road > 0)::int) * 100, 1) from seats where won = 1)),
              ('Winners holding Largest Army', (select round(avg((vp_largest_army > 0)::int) * 100, 1) from seats where won = 1)),
              ('Winners with a VP card', (select round(avg((vp_cards > 0)::int) * 100, 1) from seats where won = 1)),
              ('Winners with 3+ cities', (select round(avg((cities_final >= 3)::int) * 100, 1) from seats where won = 1))
            ) t(metric, pct)""",
        "paths": """
            select cities_final || case when cities_final = 1 then ' city, ' else ' cities, ' end || settlements_final
                   || case when settlements_final = 1 then ' settlement' else ' settlements' end board, count(*) wins,
                   round(count(*) * 100.0 / sum(count(*)) over (), 1) pct_of_wins
            from seats where won = 1 group by cities_final, settlements_final order by wins desc limit 8""",
    },
    "openings": {
        "pips": """
            select least(greatest(setup_pips, 12), 30) pips, count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 1 having count(*) >= 50 order by 1""",
        "diversity": """
            select setup_resources resources, count(*) seats, round(avg(won) * 100, 2) win_pct, round(avg(setup_pips), 1) avg_pips
            from seats group by 1 order by 1""",
        "resource": " union all ".join(f"""
            select '{r}' resource, least(setup_pips_{r}, 12) pips, count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 2 having count(*) >= 100""" for r in RES) + " order by resource, pips",
        "missing": " union all ".join(f"""
            select '{r}' resource, round(avg((setup_pips_{r} = 0)::int) * 100, 1) pct_missing,
                   round(avg(case when setup_pips_{r} = 0 then won end) * 100, 2) win_missing,
                   round(avg(case when setup_pips_{r} > 0 then won end) * 100, 2) win_having from seats""" for r in RES),
        "style": """
            select case when setup_pips_wheat + setup_pips_ore >= 2 * (setup_pips_wood + setup_pips_brick) then 'ore and wheat'
                        when setup_pips_wood + setup_pips_brick >= 2 * (setup_pips_wheat + setup_pips_ore) then 'wood and brick'
                        else 'mixed' end style, count(*) seats, round(avg(won) * 100, 2) win_pct, round(avg(setup_pips), 1) avg_pips,
                   round(avg(cities_final), 2) cities, round(avg(settlements_built), 2) settlements, round(avg(dev_bought), 2) dev_cards
            from seats group by 1 order by win_pct desc""",
        "grid": """
            select case when setup_pips < 18 then 'under 18' when setup_pips < 21 then '18-20' when setup_pips < 24 then '21-23'
                        when setup_pips < 27 then '24-26' else '27+' end pips_band, setup_resources resources,
                   count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 1, 2 order by 1, 2""",
        "harbor": """
            select case when s1_port >= 0 or s2_port >= 0 then 'opening on a harbor' else 'no harbor in the opening' end opening,
                   count(*) seats, round(avg(won) * 100, 2) win_pct, round(avg(setup_pips), 1) avg_pips from seats group by 1 order by 1""",
    },
    "dev_cards": {
        # What the network thinks a draw is worth: the buyer's own win estimate at its next decision minus at the purchase.
        "value": f"""
            with decisions as (
              select game, step, player, kind, a, value, lead(value) over (partition by game, player order by step) next_value
              from events where value is not null),
            buys as (select a card, next_value - value delta from decisions where kind = 'buy_dev' and next_value is not null and a >= 0)
            select {DEV_SQL}[card + 1] card, count(*) draws, round(avg(delta) / 10.0, 2) change_pct,
                   round((avg(delta) - (select avg(delta) from buys)) / 10.0, 2) vs_average_draw_pct
            from buys group by card order by card""",
        "played": f"""
            with decisions as (
              select game, step, player, kind, a, value, lead(value) over (partition by game, player order by step) next_value
              from events where value is not null)
            select {DEV_SQL}[a + 1] card, count(*) plays, round(avg(next_value - value) / 10.0, 2) change_pct
            from decisions where kind = 'play_dev' and next_value is not null group by a order by a""",
        "draw_win": " union all ".join(f"""
            select '{name}' card, round(avg((drew_{col} > 0)::int) * 100, 1) pct_drawing,
                   round(avg(case when drew_{col} > 0 then won end) * 100, 2) win_with,
                   round(avg(case when drew_{col} = 0 then won end) * 100, 2) win_without from seats"""
            for name, col in [("knight", "knight"), ("victory point", "vp"), ("road building", "road_building"),
                              ("year of plenty", "year_of_plenty"), ("monopoly", "monopoly")]),
        "bought": """
            select least(dev_bought, 10) bought, count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 1 order by 1""",
        "monopoly": f"""
            select {RES_SQL}[a + 1] resource, count(*) plays, round(avg(b), 2) cards_taken
            from events where kind = 'monopoly' group by a order by a""",
    },
    "harbors": {
        "summary": """
            select * from (values
              ('Own a harbor by the end', (select round(avg((ports_total > 0)::int) * 100, 1) from seats)),
              ('Own a 3:1 harbor', (select round(avg(port_generic) * 100, 1) from seats)),
              ('Own a 2:1 harbor', (select round(avg(((port_wood + port_brick + port_sheep + port_wheat + port_ore) > 0)::int) * 100, 1) from seats)),
              ('Win rate with a harbor', (select round(avg(won) * 100, 1) from seats where ports_total > 0)),
              ('Win rate without one', (select round(avg(won) * 100, 1) from seats where ports_total = 0))
            ) t(metric, pct)""",
        "type": " union all ".join(f"""
            select '{label}' harbor, round(avg(port_{col}) * 100, 1) pct_owning,
                   round(avg(case when port_{col} = 1 then won end) * 100, 2) win_pct from seats"""
            for label, col in [("3:1 any", "generic")] + [(f"2:1 {r}", r) for r in RES]),
        "timing": """
            select case when first_port_turn < 0 then 'never' when first_port_turn = 0 then 'in the opening'
                        when first_port_turn < 20 then 'turns 1-19' when first_port_turn < 40 then 'turns 20-39'
                        else 'turn 40 or later' end reached, count(*) seats, round(count(*) * 100.0 / sum(count(*)) over (), 1) pct,
                   round(avg(won) * 100, 2) win_pct
            from seats group by 1 order by min(case when first_port_turn < 0 then 999 else first_port_turn end)""",
        "trades": """
            select round(avg(bank4_trades), 2) four_to_one, round(avg(port3_trades), 2) three_to_one, round(avg(port2_trades), 2) two_to_one
            from seats""",
    },
    "trading": {
        "by_turn": """
            with t as (select (turn // 10) * 10 turn_from, kind from events where turn < 100)
            select turn_from, round(sum((kind = 'offer')::int) * 1.0 / sum((kind = 'end_turn')::int), 3) offers_per_turn,
                   round(sum((kind = 'accept')::int) * 100.0 / nullif(sum((kind in ('accept', 'decline'))::int), 0), 1) accept_pct,
                   round(sum((kind = 'trade')::int) * 1.0 / sum((kind = 'end_turn')::int), 3) trades_per_turn,
                   round(sum((kind = 'bank_trade')::int) * 1.0 / sum((kind = 'end_turn')::int), 3) bank_trades_per_turn
            from t group by 1 order by 1""",
        "demand": f"""
            with o as (select case when turn < 20 then 'turns 0-19' when turn < 40 then 'turns 20-39' else 'turn 40+' end phase_of_game,
                              {RES_SQL}[c + 1] resource from events where kind = 'offer')
            select phase_of_game, resource, round(count(*) * 100.0 / sum(count(*)) over (partition by phase_of_game), 1) pct_of_asks
            from o group by 1, 2 order by 1, 2""",
        "standing": f"""
            with answers as (
              select e.kind, case e.a when 0 then t.s0_vp when 1 then t.s1_vp when 2 then t.s2_vp else t.s3_vp end offerer_vp,
                     greatest(t.s0_vp, t.s1_vp, t.s2_vp, t.s3_vp) top_vp
              from events e join turns t on t.game = e.game and t.turn = e.turn - 1 where e.kind in ('accept', 'decline'))
            select {standing('offerer_vp')} offerer, count(*) answers, round(avg((kind = 'accept')::int) * 100, 1) accept_pct
            from answers group by 1 order by 1""",
        "volume": """
            select least(trades_proposed + trades_partnered, 20) trades, count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 1 having count(*) >= 50 order by 1""",
    },
    "robber": {
        "numbers": """
            select b number, count(*) moves, round(count(*) * 100.0 / sum(count(*)) over (), 1) pct
            from events where kind = 'robber' group by b order by b""",
        "victims": f"""
            with s as (
              select case e.a when 0 then t.s0_vp when 1 then t.s1_vp when 2 then t.s2_vp else t.s3_vp end victim_vp,
                     greatest(t.s0_vp, t.s1_vp, t.s2_vp, t.s3_vp) top_vp
              from events e join turns t on t.game = e.game and t.turn = e.turn - 1 where e.kind = 'steal')
            select {standing('victim_vp')} victim, count(*) steals, round(count(*) * 100.0 / sum(count(*)) over (), 1) pct
            from s group by 1 order by 1""",
        "summary": """
            select round((select count(*) from events where kind = 'roll' and a = 7) * 1.0 / (select count(*) from games), 2) sevens_per_game,
                   round((select count(*) from events where kind = 'robber') * 1.0 / (select count(*) from games), 2) robber_moves_per_game,
                   round(avg(discarded), 2) cards_discarded_per_player, round(avg(times_robbed), 2) times_robbed_per_player,
                   round(avg(max_hand), 1) biggest_hand
            from seats""",
    },
    "production": {
        # Cards produced by dice over the whole game (not counting trades, steals or development cards).
        "rank": f"""
            with r as (select won, prod_total, rank() over (partition by game order by prod_total desc) production_rank from seats)
            select {SEAT_SQL}[production_rank] production_rank, count(*) seats, round(avg(won) * 100, 2) win_pct,
                   round(avg(prod_total), 1) cards_produced
            from r where production_rank <= 4 group by production_rank order by production_rank""",
        "mix": " union all ".join(f"""
            select '{r}' resource, round(avg(case when won = 1 then prod_{r} * 100.0 / nullif(prod_total, 0) end), 1) winners_pct,
                   round(avg(case when won = 0 then prod_{r} * 100.0 / nullif(prod_total, 0) end), 1) others_pct,
                   round(avg(case when won = 1 then prod_{r} end), 1) winners_cards,
                   round(avg(case when won = 0 then prod_{r} end), 1) others_cards from seats""" for r in RES),
        "income": """
            select case when won = 1 then 'winners' else 'everyone else' end who, round(avg(prod_total), 1) dice,
                   round(avg(bank_received - bank_given), 1) bank_net, round(avg(dom_received - dom_given), 1) player_trades_net,
                   round(avg(stolen_gained - stolen_lost), 2) steals_net, round(avg(discarded), 2) discarded,
                   round(avg(yop_cards + monopoly_cards), 2) from_dev_cards
            from seats group by 1 order by 1 desc""",
    },
    "comebacks": {
        "position": f"""
            with t as (select t.turn, g.winner, [s0_vp, s1_vp, s2_vp, s3_vp] vps from turns t join games g using (game)
                       where t.turn in (12, 24, 36, 48)
                       qualify row_number() over (partition by game, t.turn order by s0_vp + s1_vp + s2_vp + s3_vp) = 1),
                 w as (select turn, list_count(list_filter(vps, lambda x: x > vps[winner + 1])) + 1 winner_place from t)
            select turn, {SEAT_SQL}[winner_place] place, count(*) games,
                   round(count(*) * 100.0 / sum(count(*)) over (partition by turn), 1) pct_of_winners
            from w group by 1, 2 order by 1, 2""",
        "pace": """
            select case when won = 1 then 'winners' else 'everyone else' end who,
                   round(avg(case when first_settlement_turn >= 0 then first_settlement_turn end), 1) first_new_settlement,
                   round(avg(case when first_city_turn >= 0 then first_city_turn end), 1) first_city,
                   round(avg(case when first_dev_turn >= 0 then first_dev_turn end), 1) first_dev_card,
                   round(avg(case when turn_vp5 >= 0 then turn_vp5 end), 1) reach_5_vp,
                   round(avg(case when turn_vp8 >= 0 then turn_vp8 end), 1) reach_8_vp
            from seats group by 1 order by 1 desc""",
    },
    "placement": {
        "which": """
            select 'first settlement' settlement, least(greatest(s1_pips, 5), 13) pips, count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 2 having count(*) >= 50
            union all
            select 'second settlement', least(greatest(s2_pips, 5), 13), count(*), round(avg(won) * 100, 2)
            from seats group by 2 having count(*) >= 50 order by 1, 2""",
        "balance": """
            select case when s1_pips > s2_pips + 1 then 'first is stronger' when s2_pips > s1_pips + 1 then 'second is stronger'
                        else 'about equal' end split, count(*) seats, round(avg(won) * 100, 2) win_pct,
                   round(avg(s1_pips), 1) first_pips, round(avg(s2_pips), 1) second_pips
            from seats group by 1 order by 1""",
    },
    "foresight": {
        "leader": """
            with t as (select t.turn, g.winner, [s0_vp, s1_vp, s2_vp, s3_vp] vps from turns t join games g using (game)
                       where t.turn in (10, 20, 30, 40, 50, 60))
            select turn, count(*) games,
                   round(avg(case when list_count(list_filter(vps, lambda x: x = list_max(vps))) = 1
                                  then (vps[winner + 1] = list_max(vps))::int end) * 100, 1) sole_leader_wins_pct
            from t group by 1 order by 1""",
        "lead": """
            with t as (select g.winner, [s0_vp, s1_vp, s2_vp, s3_vp] vps from turns t join games g using (game) where t.turn = 40),
                 r as (select winner, vps, list_max(vps) top, list_sort(vps, 'DESC')[2] runner_up from t)
            select least(top - runner_up, 5) lead_vp, count(*) games, round(avg((vps[winner + 1] = top)::int) * 100, 1) leader_wins_pct
            from r where top > runner_up group by 1 order by 1""",
        "calibration": """
            select least(floor(value / 100), 9) * 10 predicted_from, count(*) turns,
                   round(avg(value) / 10.0, 1) predicted_pct, round(avg((g.winner = t.player)::int) * 100, 1) actual_pct
            from turns t join games g using (game) where value is not null group by 1 order by 1""",
        "first_city": """
            select case when first_city_turn < 0 then 'never' when first_city_turn < 10 then 'by turn 9'
                        when first_city_turn < 20 then 'turns 10-19' when first_city_turn < 30 then 'turns 20-29' else 'turn 30 or later' end first_city,
                   count(*) seats, round(avg(won) * 100, 2) win_pct
            from seats group by 1 order by min(case when first_city_turn < 0 then 999 else first_city_turn end)""",
    },
}


def clean(record):
    out = {}
    for k, v in record.items():
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            v = None
        out[k] = v
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path, default=ROOT / "runs/library")
    args = parser.parse_args()
    db = duckdb.connect(str(args.library / "library.duckdb"), read_only=True)
    manifest = json.loads((args.library / "manifest.json").read_text())
    games = db.execute("select count(*) from games").fetchone()[0]
    out_dir = args.library / "report"
    library = args.library.resolve().relative_to(ROOT) if args.library.resolve().is_relative_to(ROOT) else args.library
    out_dir.mkdir(exist_ok=True)
    network = f"training step {manifest.get('step') or '?'}, {manifest['search']['simulations']} simulations per move"
    combined = {}
    for question, views in QUESTIONS.items():
        rows, meta = [], [
            {"label": "Games", "value": f"{games:,} self-play games, four copies of the same network"},
            {"label": "Network", "value": network},
            {"label": "Tables", "value": f"games, seats, turns and events from tools/library_tables.py (exact replays of {library})"},
        ]
        for view, sql in views.items():
            for record in db.execute(sql).df().to_dict(orient="records"):
                rows.append({"view": view, **clean(record)})
            meta.append({"label": f"{view}.sql", "value": " ".join(sql.split()), "type": "code", "lang": "sql"})
        (out_dir / f"{question}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
        combined[question] = rows
    (out_dir / "all.json").write_text(json.dumps(combined, indent=1))
    print(f"wrote {len(QUESTIONS)} question files to {out_dir} from {games} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
