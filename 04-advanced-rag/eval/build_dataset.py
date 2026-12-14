"""Source of the labelled evaluation set. Writes eval/questions.json.

Each question is labelled with EVIDENCE: short verbatim strings from the knowledge base that must be in the
retrieved context for the LLM to be able to answer. One inner list = alternatives (any of them is enough);
several inner lists = several facts are needed. FACTS are regexes the final answer has to match (one per fact).

The split is positional (every 3rd question of each type goes to dev), so it cannot be tuned to the results.
"""
import json
from pathlib import Path

D = [  # direct: the topic is named
 ("What are the key squares for a pawn in king and pawn endings?", ["key squares are the three squares two ranks in front"], "two ranks|2 ranks"),
 ("How do I win the Lucena position?", ["move your rook to the 4th rank"], "4th|fourth|bridge"),
 ("How does the Philidor defence in rook endings work?", ["keep your rook on your third rank"], "third|3rd|6th|sixth"),
 ("What is the Tarrasch rule about rooks?", ["rooks should be placed behind passed pawns"], "behind"),
 ("Which setups exist in the Dutch Defence?", ["Main setups: the Stonewall"], "stonewall"),
 ("What is the pyramid in the London System?", ["building the 'pyramid' c3-d4-e3"], "c3.{0,12}d4.{0,12}e3"),
 ("What does zwischenzug mean?", ["is an unexpected forcing move"], "in-between|intermediate|unexpected|forcing"),
 ("When does the Saturday club tournament start?", ["Saturday 11:00: rapid club tournament"], "11:00|11 ?am"),
 ("What homework do club students get every week?", ["10 puzzles per day"], "10 puzzles|ten puzzles"),
 ("How many Saturday games do I need before I can enter an official rated tournament?", ["at least 20 games"], "\\b20\\b|twenty"),
 ("What is the minority attack in the Queen's Gambit?", ["minority attack: pawns b4-b5"], "b4|b5|c6"),
 ("What are the typical conditions for the Greek Gift sacrifice?", ["no black knight on f6"], "d3|g5|f6"),
 ("What is the difference between an absolute and a relative pin?", ["Absolute pin: the piece behind is the king"], "king"),
 ("What is the wrong bishop endgame?", ["bishop does not control the promotion square"], "promotion|promoting|corner"),
 ("What is triangulation in chess?", ["king manoeuvre that loses a tempo"], "tempo|zugzwang|opponent to move"),
 ("What is the Austrian Attack against the Pirc?", ["the Austrian Attack 4.f4"], "f4"),
 ("How much is the bishop pair worth?", ["usually worth about half a pawn"], "half a pawn|0\\.5"),
 ("What is the Marshall Attack?", ["Marshall Attack 8...d5"], "d5"),
 ("Who developed the concept of prophylaxis?", ["developed by Aron Nimzowitsch"], "nimzowitsch"),
 ("What is the box method?", ["The rook cuts off the king along a rank or file"], "rook"),
]
P = [  # paraphrase: the situation is described, the term is not used
 ("My opponent's pawn is running to promote and only my king can chase it. How do I know if I get there in time?", ["imaginary square from the pawn"], "square"),
 ("I got mated on the first row because my own pawns blocked my king. How do I prevent that?", ["make 'luft'"], "luft|h3|escape"),
 ("One enemy piece is guarding two things at the same time. How can I punish that?", ["must defend two things at once", "Any piece with two jobs is a target"], "overload|captur|attack"),
 ("How do I stop my opponent's idea before they even start it?", ["preventing your opponent's plan before it happens", "What does my opponent want to do"], "prophyla|opponent want"),
 ("A knight checkmated a king that was completely surrounded by its own pieces. What is that called?", ["knight checkmate against a king surrounded"], "smothered"),
 ("Can I agree to split the point early in a club game?", ["Draw offers are allowed only after move 30"], "30"),
 ("What must I do with my mobile during a round?", ["Phones must be switched off"], "switched off|turned off|arbiter|switch"),
 ("I have a lone central pawn with no neighbours on the adjacent files. How should I play?", ["it gives space and outposts"], "d5|attack|outpost|space"),
 ("I'm rated 1050. What does our club want me to play as Black versus the king's pawn?", ["play the Caro-Kann Defence with the Classical Variation"], "caro"),
 ("I'm rated 1500 and like sharp positions. What does the coach recommend against 1.e4?", ["Sicilian Najdorf (for tactical players)"], "najdorf|sicilian"),
 ("I want to lure the enemy king onto a terrible square by giving up a piece. What is this idea called?", ["it lures an enemy piece"], "decoy|attraction"),
 ("My bishop steps aside and suddenly my rook behind it is hitting their queen. What do we call it?", ["uncovers an attack by a line piece"], "discover"),
 ("I attack the queen along a line, she moves and I win the rook that stood behind her. What is this trick?", ["is the reverse of a pin", "a less valuable piece behind it is captured"], "skewer"),
 ("How should I think on each turn so I don't hang pieces?", ["do a blunder check", "first look at all checks"], "checks|blunder"),
 ("The queens are traded. Should my king keep hiding or come out?", ["centralise the king early", "the king becomes a strong fighting piece"], "cent|active|come out|fighting"),
 ("I have an extra pawn far away from everything else in a pawn ending. How do I use it?", ["the enemy king must go and stop it"], "king"),
 ("Where can I put my horse so that no pawn can ever kick it away?", ["where a piece cannot be chased away"], "outpost|d5|e5"),
 ("I don't want to memorise much and want the same plan with White against everything. What should I play?", ["the same plan works against almost every Black setup"], "london"),
 ("How long before an event should I stop learning new lines?", ["one week of no new openings"], "week|7 days"),
 ("What clock setting do we use for the practice games at the end of the week?", ["15+10 time control"], "15 ?\\+ ?10"),
 ("On which evening do we work on endings?", ["Wednesday 18:00-19:30"], "wednesday"),
 ("How do I get rid of the piece that protects h7 so that my queen can mate?", ["a knight on f6 that defends h7"], "f6|captur|exchang"),
 ("What does a rook achieve when it penetrates to the opponent's second row?", ["A rook on the 7th attacks pawns from the side"], "pawn"),
 ("In which defence does Black's queen come out already on move two?", ["the queen is attacked and must move", "The cost is the tempo lost with the queen"], "scandinavian"),
 ("What can I do about my awful bishop that is stuck behind the e6 pawn?", ["the bishop can be activated via"], "b6|a6|d7|b5"),
 ("What should a new player aim for in the first ten moves?", ["control the centre (e4, d4, e5, d5)", "A practical checklist after about 10 moves"], "develop|castl|cent"),
 ("Two kings face each other with one empty square between them. Who is happy about that?", ["The side NOT to move 'has the opposition'"], "not to move|other king|opposition"),
 ("My kid keeps drawing by accident with a queen against a bare king. Any advice?", ["Watch out for stalemate"], "stalemate"),
 ("Which opening gives up the f-pawn on move two for an attack?", ["offers the f-pawn"], "king's gambit"),
 ("How often does the coach look at my opening notebook?", ["checked by the coach once per month"], "month"),
]
N = [  # notation: ECO codes and move orders, the way Lichess / chess.com label a game
 ("My game on Lichess was labelled C42. Which beginner mistake should I avoid as Black?", ["3...Nxe4? is a classic beginner mistake", "in the Petrov trap"], "Nxe4"),
 ("What are the plans for both sides in E97?", ["The plans are opposite"], "queenside|kingside|f5|c5"),
 ("Which opening is B12 and what is Black's idea?", ["The Caro-Kann prepares"], "caro"),
 ("What are Black's main setups in A87?", ["Main setups: the Stonewall"], "stonewall|leningrad"),
 ("What is the point of 1.d4 Nf6 2.c4 e6 3.Nc3 Bb4?", ["pins the c3 knight"], "pin|e4"),
 ("What are White's main tries after 1.e4 d6 2.d4 Nf6 3.Nc3 g6?", ["White's main tries: the Austrian"], "austrian|f4|150"),
 ("1.d4 d5 2.c4 c6: what is Black aiming for?", ["keeping the c8 bishop free", "aims for a solid structure and active"], "bishop|solid"),
 ("I reached 1.d4 Nf6 2.c4 g6 3.Nc3 d5. What is the main line?", ["4.cxd5 Nxd5 5.e4 Nxc3"], "cxd5"),
 ("What is D85 about?", ["gives White a big pawn centre and then attacks"], "cent|gr[üu]nfeld"),
 ("In E04, what does White's g2 bishop do?", ["presses along the long diagonal"], "diagonal|queenside"),
 ("How should Black attack the pawn chain in C02?", ["Against pawn chains Black attacks the base"], "c5|base"),
 ("What setup does White usually choose in B76?", ["Yugoslav Attack with Be3"], "yugoslav|Be3|f3"),
 ("What should Black play after 1.e4 e5 2.Nf3 Nc6 3.Bc4 Nf6 4.Ng5 d5 5.exd5?", ["Black should play 5...Na5"], "Na5"),
 ("What happens after 1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Bxc6 dxc6 5.Nxe5?", ["regains the pawn with 5...Qd4"], "Qd4"),
 ("After 1.e4 e5 2.f4 exf4, what does White usually play and why?", ["White usually plays 3.Nf3 to prevent"], "Nf3"),
 ("What replies does Black have in C45?", ["Black's main replies are 4...Bc5"], "Bc5|Nf6"),
 ("After 1.e4 d5 2.exd5 Qxd5 3.Nc3, where should the queen go?", ["usually to a5 or d6"], "a5|d6"),
 ("My database says A29. What kind of opening is that?", ["1...e5 (Reversed Sicilian)"], "english|reversed"),
 ("What is White's idea in A07?", ["attacks it from the flanks with c4"], "c4|flank|fianchetto"),
 ("What is the standard freeing plan for Black in D37?", ["free the position with ...c5 or ...e5"], "c5|e5"),
 ("What variation is 1.e4 c6 2.d4 d5 3.exd5 cxd5 4.c4 and what structure does it give?", ["Panov-Botvinnik 3.exd5 cxd5 4.c4"], "panov|isolated"),
 ("Which sharp lines come up in D45?", ["leads to sharp lines like the Meran"], "meran|botvinnik"),
 ("What is the main line of D17?", ["3.Nf3 Nf6 4.Nc3 dxc4 5.a4 Bf5"], "dxc4|a4|Bf5"),
 ("What is 1.d4 f5 2.e4 called?", ["Staunton Gambit 2.e4"], "staunton"),
]
F = [  # follow-up: (previous question, previous answer, question) - the question makes no sense alone
 ("What is the Lucena position?", "It is the key winning position in rook and pawn versus rook.", "And how exactly do I win it?", ["move your rook to the 4th rank"], "4th|fourth|bridge"),
 ("Tell me about the Caro-Kann.", "Black prepares ...d5 with ...c6 and keeps a solid structure.", "What mistake do people usually make in it?", ["Common mistake: delaying development"], "develop|h4|space"),
 ("What is the King's Indian Defence?", "Black lets White take the centre and strikes back later.", "What are the plans for each side?", ["The plans are opposite"], "queenside|kingside|f5|c5"),
 ("What do we do at the club on Friday?", "Training games with analysis afterwards.", "And what happens the day after?", ["Saturday 11:00: rapid club tournament"], "tournament|11:00"),
 ("I'm rated 1000. What should I play as White in our club?", "Coach Aidana recommends 1.e4 and the Italian Game.", "And as Black against 1.d4?", ["play the Queen's Gambit Declined with 2...e6"], "queen's gambit declined|QGD"),
 ("I'm rated 1400. What should I play as Black against 1.e4 in our club?", "The Sicilian Najdorf or 1...e5 with the Berlin Defence.", "And against 1.d4?", ["the main defence is the Nimzo-Indian"], "nimzo"),
 ("What is a fork?", "One piece attacks two or more enemy pieces at once.", "How do I spot them in my own games?", ["How to find forks"], "undefended|loose|knight"),
 ("What is a pin?", "A line piece attacks a piece that cannot move without exposing a more valuable one.", "How do I get out of one?", ["How to break a pin"], "interpos|block|counter|move"),
 ("What is a skewer?", "It is the reverse of a pin.", "Give me a typical example.", ["a rook check along a rank forces the king"], "rook"),
 ("What is the Greek Gift?", "The bishop sacrifice Bxh7+ against a castled king.", "When does it not work?", ["the sacrifice may fail"], "g5|g6|h6|defen"),
 ("What is the Philidor position?", "The basic draw in rook and pawn versus rook.", "What do people usually get wrong there?", ["passive defence with the rook on the back rank too early"], "passive|back rank"),
 ("How does the French Defence start?", "1.e4 e6 2.d4 d5.", "Why is the bishop such a problem?", ["blocked by the e6 pawn"], "e6|block"),
 ("What is the Dutch Defence?", "Black answers 1.d4 with 1...f5 and fights for e4.", "Does it have any drawbacks?", ["slightly weakens Black's king"], "king|e8|weak"),
 ("What is the Nimzo-Indian?", "Black pins the c3 knight with ...Bb4.", "Which replies does White have?", ["Main replies: 4.e3 (Rubinstein)"], "e3|Qc2|a3"),
 ("What is the Scandinavian?", "Black challenges e4 at once with 1...d5.", "What is the price for that?", ["The cost is the tempo lost with the queen"], "tempo|queen"),
 ("What is a smothered mate?", "A knight mates a king surrounded by its own pieces.", "Can you show me the classic sequence?", ["Nf7+ Kg8, Nh6+"], "Nh6|Qg8"),
 ("What is the rule of the square?", "It tells whether a king can catch a passed pawn.", "What if it hasn't moved yet?", ["a pawn on its starting rank can move two squares"], "two squares|one rank|further"),
 ("What is an isolated queen's pawn?", "A d-pawn with no friendly pawns on the c- and e-files.", "How do I play against it?", ["blockade the square in front of it"], "blockad"),
 ("What is the London System?", "A setup with an early Bf4 and the c3-d4-e3 pyramid.", "Is there anything bad about it?", ["rarely gives a big advantage"], "advantage|middlegame"),
 ("How do I prepare for a tournament at our club?", "One week of no new openings and enough sleep.", "And what do I have to do during the game itself?", ["write down every move"], "write|CCT|30 seconds|phone"),
 ("What is the Catalan?", "A Queen's Gambit setup with a kingside fianchetto.", "What can Black do about it?", ["Black chooses between the Open Catalan"], "dxc4|open|closed"),
 ("What is overloading?", "A piece has to defend two things at once.", "How do I look for it?", ["list what each enemy defender protects"], "list|defend|two"),
 ("What is deflection?", "Forcing an enemy piece away from an important duty.", "How is removing the defender different from that?", ["the defender is destroyed rather than forced to move"], "destroy|eliminat|captur"),
]
S = [  # topic switch: there is a history, but the new question is about something else (guards against over-rewriting)
 ("What is the Lucena position?", "It is the key winning position in rook and pawn versus rook.", "What time is the Monday tactics session?", ["Monday 18:00-19:30"], "18:00|6 ?pm"),
 ("Tell me about the Italian Game.", "White puts the bishop on c4 and aims at f7.", "What is a double check?", ["A double check (both pieces give check)"], "both|two|king move"),
 ("What homework do we get every week?", "10 puzzles per day and one annotated game.", "Which opening should a player rated 1000 choose as White in our club?", ["As White, play 1.e4 and the Italian Game"], "italian"),
 ("What is the Sicilian Dragon?", "A Sicilian with ...g6 and the bishop on g7.", "How do I checkmate with a king and a rook?", ["The rook cuts off the king along a rank or file"], "box|rook"),
]
M = [  # multi: two different facts are needed
 ("Compare the Lucena and Philidor positions: which one wins and which one draws?", [["most important winning position in rook"], ["the basic draw in rook and pawn versus rook"]], ["lucena[^.]*win|win[^.]*lucena", "philidor[^.]*dr[ae]w|dr[ae]w[^.]*philidor"]),
 ("What is the difference between deflection and overloading?", [["Deflection forces an enemy piece away"], ["must defend two things at once"]], ["away|lure|force", "two"]),
 ("Where does Black's light-squared bishop go in the Caro-Kann compared with the French?", [["the light-squared bishop is not locked in"], ["blocked by the e6 pawn", "like the c8 bishop in the French Defence"]], ["f5|g4", "e6|block|lock"]),
 ("What does the club recommend against 1.d4 for beginners and for the intermediate group?", [["play the Queen's Gambit Declined with 2...e6"], ["the main defence is the Nimzo-Indian"]], ["queen's gambit declined|QGD", "nimzo"]),
 ("What is the difference between a pin and a skewer?", [["cannot move without exposing a more valuable piece"], ["is the reverse of a pin"]], ["cannot move|can't move|expos", "revers|valuable"]),
 ("How does Black treat the centre in the King's Indian and in the Grünfeld?", [["Black lets White occupy the centre, then strikes"], ["gives White a big pawn centre and then attacks"]], ["e5|c5|strike", "attack"]),
 ("What do I need for official rated tournaments, and when are the qualifying club games played?", [["at least 20 games in the Saturday"], ["Saturday 11:00: rapid club tournament"]], ["\\b20\\b", "11:00|saturday"]),
 ("Which basic mates should a beginner master and on which day does the club train them?", [["use the queen to restrict the enemy king", "the 'box method'"], ["basic mates with queen and rook"]], ["rook", "wednesday"]),
 ("Where does White's bishop belong in the London and in the Catalan?", [["dark-squared bishop to f4 early"], ["presses along the long diagonal"]], ["f4", "g2|diagonal"]),
 ("What is the difference between a smothered mate and a back-rank mate?", [["knight checkmate against a king surrounded"], ["the king is trapped by its own pawns in front of it"]], ["knight", "rook|queen"]),
]
U = [  # unanswerable: the knowledge base has no answer, the assistant must say so
 "How much does club membership cost per month?", "What is the address of the club?", "Who won the last World Championship match?",
 "How do I mate with a bishop and a knight?", "What is the main line of the Benko Gambit?", "What is the idea of Alekhine's Defence?",
 "Can I get a refund if I miss a lesson?", "When does the club's summer camp start?", "How do I cook plov?",
 "Which laptop should I buy for chess engines?", "What is the phone number of coach Aidana?", "How does castling work in Chess960?",
]


def build() -> list[dict]:
    out = []

    def add(kind, items):
        for i, item in enumerate(items):
            out.append({"id": f"{kind}-{i + 1:02d}", "type": kind, "split": "dev" if i % 3 == 0 else "test", **item})

    for kind, rows in (("direct", D), ("paraphrase", P), ("notation", N)):
        add(kind, [{"question": q, "history": [], "evidence": [e], "facts": [f]} for q, e, f in rows])
    for kind, rows in (("followup", F), ("switch", S)):
        add(kind, [{"question": q, "history": [{"role": "user", "content": pq}, {"role": "assistant", "content": pa}],
                    "evidence": [e], "facts": [f]} for pq, pa, q, e, f in rows])
    add("multi", [{"question": q, "history": [], "evidence": e, "facts": f} for q, e, f in M])
    add("unanswerable", [{"question": q, "history": [], "evidence": [], "facts": []} for q in U])
    return out


if __name__ == "__main__":
    path = Path(__file__).with_name("questions.json")
    rows = build()
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(rows)} questions -> {path}")
