#!/usr/bin/env python3
"""Build the static Mooncake Wrapped dataset from a verified GitHub snapshot."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path


def load_rows(snapshot, filename, manifest):
    content = (snapshot / filename).read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["files"][filename]["sha256"]:
        raise ValueError(f"{filename} does not match the snapshot manifest")
    return [json.loads(line) for line in content.splitlines()]


def human_id(account):
    return account["id"] if account and account["__typename"] == "User" else None


def format_pr(pr):
    return {field: pr[field] for field in ("number", "title", "url", "createdAt", "mergedAt")}


def activity(prs, primary_directory):
    months = [0] * 12
    directories = Counter()
    for pr in prs:
        months[int(pr["mergedAt"][5:7]) - 1] += 1
        directory = primary_directory.get(pr["number"])
        if directory:
            directories[directory] += 1
    return {
        "months": months,
        "added": sum(pr["additions"] for pr in prs),
        "removed": sum(pr["deletions"] for pr in prs),
        "directories": sorted(directories.items(), key=lambda pair: (-pair[1], pair[0])),
    }


def build(snapshot):
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    context = json.loads((snapshot / "recap-context.json").read_text(encoding="utf-8"))
    start = manifest["startInclusiveUtc"]
    prior_year = str(int(start[:4]) - 1)
    cutoff = manifest["cutoffInclusiveUtc"]
    if context["cutoffInclusiveUtc"] != cutoff:
        raise ValueError("Release and historical context uses a different cutoff")

    def in_window(date):
        return bool(date and start <= date <= cutoff)

    raw_prs = load_rows(snapshot, "merged-prs.jsonl", manifest)
    prs = {
        pr["number"]: pr for pr in raw_prs
        if pr["baseRefName"] == "main" and in_window(pr["mergedAt"]) and human_id(pr["author"])
    }
    by_author = defaultdict(list)
    for pr in sorted(prs.values(), key=lambda row: (row["mergedAt"], row["number"])):
        by_author[human_id(pr["author"])].append(pr)
    author_info = {
        entry["author"]["id"]: entry for entry in load_rows(snapshot, "first-pr-by-author.jsonl", manifest)
    }
    if by_author.keys() != author_info.keys():
        raise ValueError("The author index and merged PRs cover different accounts")
    accounts = {author_id: entry["author"] for author_id, entry in author_info.items()}

    edits_by_directory = defaultdict(Counter)
    for file in load_rows(snapshot, "pr-files.jsonl", manifest):
        directory, separator, _ = file["path"].partition("/")
        if file["prNumber"] in prs and separator:
            edits_by_directory[file["prNumber"]][directory] += file["additions"] + file["deletions"]
    primary_directory = {
        number: min(edits, key=lambda directory: (-edits[directory], directory))
        for number, edits in edits_by_directory.items()
    }

    first_merge = context["firstMergedMainPrByAuthorId"]
    newcomers = {author_id for author_id in accounts if in_window(first_merge[author_id]["mergedAt"])}
    reviewers_of = defaultdict(set)
    reviewed_by = defaultdict(set)
    mentees_of = defaultdict(set)
    collaborators_of = defaultdict(Counter)
    for review in load_rows(snapshot, "pr-reviewers.jsonl", manifest):
        number = review["prNumber"]
        reviewer = review["reviewer"]
        reviewer_id = human_id(reviewer)
        if number not in prs or not reviewer_id or not review["reviewCountInWindow"]:
            continue
        author_id = human_id(prs[number]["author"])
        if reviewer_id == author_id:
            continue
        accounts.setdefault(reviewer_id, reviewer)
        reviewers_of[number].add(reviewer_id)
        reviewed_by[reviewer_id].add(number)
        collaborators_of[author_id][reviewer_id] += 1
        if author_id in newcomers and number == author_info[author_id]["firstPr"]["number"]:
            mentees_of[reviewer_id].add(author_id)

    issues = load_rows(snapshot, "issues.jsonl", manifest)
    discussed_by = defaultdict(set)
    for event in issues:
        account_id = human_id(event["author"])
        if account_id and in_window(event["createdAt"]):
            discussed_by[account_id].add(event["number"])
    for event in load_rows(snapshot, "issue-comments.jsonl", manifest):
        account_id = human_id(event["author"])
        if account_id and in_window(event["createdAt"]):
            discussed_by[account_id].add(event["issueNumber"])

    release_for = {}
    release_timeline = []
    for release in sorted(context["releases"], key=lambda row: row["publishedAt"]):
        if not in_window(release["publishedAt"]):
            continue
        label = {field: release[field] for field in ("tag", "publishedAt", "url")}
        release_timeline.append(label)
        for number in release["includedPrNumbers"]:
            release_for.setdefault(number, release["tag"])

    size_groups = Counter(map(len, by_author.values()))
    cohort = 0
    percentiles = {}
    for size, accounts_with_size in sorted(size_groups.items(), reverse=True):
        cohort += accounts_with_size
        percentiles[size] = ceil(100 * cohort / len(by_author))

    people = {}
    for account in sorted(author_info, key=lambda key: accounts[key]["login"].lower()):
        profile = accounts[account]
        owned = by_author[account]
        peers = sorted(collaborators_of[account].items(), key=lambda pair: (
            -pair[1], accounts[pair[0]]["login"].lower(),
        ))
        tags = {release_for[pr["number"]] for pr in owned if pr["number"] in release_for}
        carryover = next((pr["number"] for pr in owned if pr["createdAt"][:4] == prior_year), None)
        login = profile["login"]
        people[login.lower()] = {
            "login": login,
            "name": profile["name"] or login,
            "avatar": profile["avatarUrl"],
            **activity(owned, primary_directory),
            "firstPR": format_pr(owned[0]),
            "firstSubmitted": format_pr(author_info[account]["firstPr"]),
            "firstMainMergeThisYear": account in newcomers,
            "carryoverPR": carryover,
            "maxNetRemoved": max(0, max(pr["deletions"] - pr["additions"] for pr in owned)),
            "maxReviewers": max(len(reviewers_of.get(pr["number"], ())) for pr in owned),
            "reviewed": len(reviewed_by[account]),
            "partners": len(peers),
            "peers": [accounts[peer]["login"] for peer, _ in peers[:6]],
            "buddyCount": peers[0][1] if peers else 0,
            "issues": len(discussed_by[account]),
            "mentees": len(mentees_of[account]),
            "releases": len(tags),
            "releaseTags": [release["tag"] for release in release_timeline if release["tag"] in tags],
            "percentile": percentiles[len(owned)],
        }

    community = {
        "login": "mooncake",
        **activity(prs.values(), primary_directory),
        "contributors": len(by_author),
        "newcomers": len(newcomers),
        "reviewed": len(reviewers_of),
        "newIssues": len(issues),
        "issues": len(set().union(*discussed_by.values())),
        "releases": len(release_timeline),
        "releaseTimeline": release_timeline,
        "ecosystem": [entry for entry in context["ecosystem"] if in_window(entry["date"] + "T00:00:00Z")],
    }
    featured = max(people.values(), key=lambda person: sum(person["months"]))["login"].lower()
    return {"cutoff": cutoff, "featured": featured, "community": community}, people


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Directory containing the GitHub snapshot and recap-context.json")
    args = parser.parse_args()
    recap, people = build(args.snapshot)
    output = Path(__file__).resolve().parents[1] / "static/wrapped/mooncake/2026/recap-data.js"

    def encode(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    rows = [f"  {encode(login)}: {encode(profile)}" for login, profile in people.items()]
    output.write_text(
        "// Generated by scripts/mooncake-wrapped-2026.py.\n"
        f"export const recap = {encode(recap)};\n"
        "export const people = {\n" + ",\n".join(rows) + "\n};\n",
        encoding="utf-8",
    )
    print(f"{len(people)} personal recaps and the community recap written to {output}")


if __name__ == "__main__":
    main()
