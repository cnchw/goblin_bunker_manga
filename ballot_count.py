from collections import defaultdict

import pandas as pd
from hyperfuzz import fuzz

manga = pd.read_csv('data/manga_dataset.csv')
# we have exactly 1 Doujinshi in our ballots, and I'd love to avoid title collisions, so a lil hardcoding
game_club_slice = manga.title.apply(str.lower) == 'game-bu'
manga = manga.loc[(manga['type'] == 'Manga') | game_club_slice, :].reset_index()

resp = pd.read_csv('data/responses/clean_responses.csv')

def len10_list(): return [0] * 10
to_str_lower = lambda x: str(x).lower()

titles = manga.loc[:,['mal_id', 'title', 'title_english']].copy()
titles['title'] = titles['title'].apply(to_str_lower)
titles['title_english'] = titles['title_english'].apply(to_str_lower)

results = defaultdict(len10_list) # mal_id: [1st place votes ... 10th place votes]
checks = defaultdict(list) # ballot_id: [(resp_title, [3 nearest matches], vote position)]

for _, row in resp.iterrows():
    ballot_id = row['discord_handle']
    # filter in case fewer than 10 manga on the ballot
    row = row[row.notnull()]
    for idx in row.index:
        if idx not in ('Timestamp', 'discord_handle'):
            resp_title = row[idx]
            resp_title = resp_title.lower().strip()

            idx = int(idx.replace('.','')) - 1

            title_match = titles.title == resp_title
            title_eng_match = titles.title_english == resp_title

            # why don't I just use .any(), why am I like this
            if title_eng_match.sum() != 0:
                # technically mixing numpy int64s with Python ints but it's fineeeee
                mal_id = titles.loc[title_eng_match, 'mal_id'].values[0]
                results[mal_id][idx] += 1
            elif title_match.sum() != 0:
                mal_id = titles.loc[title_match, 'mal_id'].values[0]
                results[mal_id][idx] += 1
            else:
                # damerau_lev dist into the checks data structure
                dl_dists = fuzz.w_ratio_batch(
                    [(resp_title, t) for t in titles.title]
                )
                dl_dists_english = fuzz.w_ratio_batch(
                    [(resp_title, t) for t in titles.title_english]
                )

                titles['dl_dists'] = dl_dists
                titles['dl_dists_english'] = dl_dists_english

                min_titles = titles.sort_values('dl_dists', ascending=False).head(3)
                min_titles = [(y.mal_id,y.title) for x,y in min_titles.iterrows()]
                min_titles_english = titles.sort_values('dl_dists_english', ascending=False).head(3)
                min_titles_english = [(y.mal_id,y.title_english) for x,y in min_titles_english.iterrows()]

                check_titles = (min_titles_english, min_titles)
                # take lowest of the two bc it feels like the more likely source for intended title will be in the closer pile
                title_flag = 1 if titles['dl_dists'].min() < titles['dl_dists_english'].min() else 0
                checks[ballot_id].append((resp_title, check_titles[title_flag], idx))

# take closest damerau-levenshtein option and add it to the pile
for k in checks:
    for miss in checks[k]:
        closest_mal_id = miss[1][0][0]
        idx = miss[-1]
        results[closest_mal_id][idx] += 1

received_vote_slice = pd.Series([m in results for m in manga.mal_id])
tally_columns_map = {0:'first',
                     1:'second',
                     2:'third',
                     3:'fourth',
                     4:'fifth',
                     5:'sixth',
                     6:'seventh',
                     7:'eighth',
                     8:'ninth', 
                     9:'tenth'
                    }

scores_df = pd.DataFrame(results).T.rename(tally_columns_map, axis=1)

def tally(x: pd.Series):
    # BBWAA MVP scoring bc it's more fun
    return (
        x['first'] * 14
        + x['second'] * 9
        + x['third'] * 8
        + x['fourth'] * 7
        + x['fifth'] * 6
        + x['sixth'] * 5
        + x['seventh'] * 4
        + x['eighth'] * 3
        + x['ninth'] * 2
        + x['tenth'] * 1
    )

scores_df['goblin_bunker_score'] = scores_df.apply(tally, axis=1)
manga_output_cols = ['mal_id', 'rank', 'title', 'title_english', 'synopsis', 'chapters', 'volumes',
                     'status', 'authors', 'genres', 'themes', 'demographics']
manga_winners_df = manga.loc[received_vote_slice, manga_output_cols].copy().set_index('mal_id')
manga_winners_df = manga_winners_df.join(scores_df, how='left')
manga_winners_df = manga_winners_df.sort_values('goblin_bunker_score', ascending=False)
manga_winners_df['rank'] = manga_winners_df['goblin_bunker_score'].rank(ascending=False, method='min').astype(int)
manga_winners_df.to_csv('data/goblin_bunker_best_manga_results.csv', index=False)