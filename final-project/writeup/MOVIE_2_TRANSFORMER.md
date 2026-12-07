# Movie 2: How a transformer works (stop-motion with voice-over, about 3 min)

Each scene has **what to film** and **what to say**. The voice-over is about 480 words, which is
roughly 3 minutes at a relaxed pace. To get under 2½ minutes, skip scene 6. To stretch toward 4
minutes, slow down in scene 4, the attention scene, which is the important one.

The movie uses the **tiny transformer from my spreadsheet** (it predicts the next color of a
flag) as the example. The numbers below are its real numbers. It then scales up to the
**Qwen2.5-0.5B** transformer that runs on Snow-Q.

**Props:**
- paper tiles, one per token: `EUROPE`, `AFRICA`, `ASIA`, `AMERICAS`, `red`, `orange`,
  `yellow`, `green`, `blue`, `white`, `black`, `END`
- small number cards
- three colored strips for Query (yellow), Key (blue) and Value (green)
- a cardboard "softmax" funnel
- a bar chart made of paper strips
- the snowman.

---

## 1. Hook (0:00 – 0:15)

**Film:** the snowman. A paper speech bubble slides in: "wave twice and tell me your tilt". The
bubble drops into the UNO Q, then the arm waves (real footage is fine).

**Say:**
> This is Snow-Q. When I send it "wave twice and tell me your tilt", a language model running on
> the board turns my words into a plan. That model is a transformer. Here's how a transformer
> works, starting with the tiny one I built in a spreadsheet.

## 2. Tokens (0:15 – 0:35)

**Film:** the 12 paper tiles spread out on the table. Slide `EUROPE` and `red` into a row in the
middle; the others slide away.

**Say:**
> A transformer reads tokens, which are pieces of text. My spreadsheet model knows only twelve
> tokens: four continents, seven flag colors, and END. Given a continent and the first color of
> a flag, its job is to predict the next color. Snow-Q's model works the same way, but it knows
> about a hundred and fifty thousand tokens: words and pieces of words.

## 3. Embeddings (0:35 – 1:00)

**Film:** under `EUROPE`, two number cards flip over: **1.5** and **1.0**. Under `red`: **0.1**
and **−0.3**. Then a "position" card slides under each tile and the numbers change to the sums
(`EUROPE` → 2.7, 1.8; `red` → 2.9, 3.3).

**Say:**
> Each token becomes a list of numbers called an embedding. In my spreadsheet each token gets just
> two numbers: EUROPE is 1.5 and 1.0, red is 0.1 and minus 0.3. The model also adds a position
> vector, so it knows red came second. Nobody picks these numbers by hand. They are learned
> during training.

## 4. Attention (1:00 – 1:50)

**Film:**
1. A yellow **Query** strip comes out of `red`.
2. Blue **Key** strips come out of both tiles.
3. The Query lines up with each Key in turn, and a score card appears: **−11.0** for EUROPE,
   **−18.6** for red.
4. Both scores drop into the softmax funnel and come out as **100%** (EUROPE) and **0%** (red).
5. Green **Value** strips flow from EUROPE into `red`, a thick stream for 100% and none for 0%.

**Say:**
> Next comes attention, the key idea. The newest token asks a question, called the query. Every
> token so far offers a key, which says what it contains, and a value, the information it would
> pass on. Each query–key pair gets a score: multiply the numbers pairwise and add them up. That's
> a dot product. Softmax turns the scores into percentages that add up to a hundred. For
> "EUROPE, red", the red token puts almost all of its attention on EUROPE, so the continent is
> what matters most. The values are mixed using those percentages, and the mix is added back onto
> the token. Now red "knows" it is on a European flag.

## 5. Predicting the next token (1:50 – 2:20)

**Film:** a bar chart builds up one strip at a time: **red 37%**, **blue 29%**, **green 25%**,
then small bars for the rest. The `red` tile slides into the row (EUROPE, red, **red**). The
whole process runs again quickly in 5–6 frames, and `END` slides in.

**Say:**
> Finally, an output layer gives a score to every possible next token, and softmax turns the
> scores into probabilities. For Europe, then red, it says red 37 percent, blue 29, green 25. We
> take the top one, add it to the sequence, and run the whole thing again. Red, red, END: a full
> flag, one token at a time. Every chatbot writes this way, one token at a time.

## 6. Scaling up to Snow-Q (2:20 – 2:50) *(optional)*

**Film:** the two-number cards are replaced by a long paper strip (896 boxes, just draw lots of
boxes). Behind the attention scene, 14 copies of the Query/Key strips fan out (attention heads).
Then the whole scene is stacked as 24 sheets of paper (layers).

**Say:**
> Snow-Q's model, Qwen 2.5, runs exactly this loop, just much bigger. It uses 896 numbers per
> token instead of two, and 14 attention heads look for different things at the same time. There
> are 24 layers stacked on top of each other, about half a billion learned numbers in total,
> squeezed down to 4 bits each so the whole thing fits in the board's memory.

## 7. Grammar and safety (2:50 – 3:15)

**Film:** the bar chart again, but most bars are covered by paper "X" stickers. Only allowed
tokens like `{` and `"skill"` stay visible. A finished plan card slides out: `arm_wave ×2`,
`imu_read tilt`, `mqtt_reply`. It goes through the ✓ gate, and the arm waves.

**Say:**
> Because it picks one token at a time, I can control what it's allowed to pick. A grammar blocks
> every token that wouldn't make a valid plan, so it can only write a plan using Snow-Q's twelve
> skills. Then ordinary code checks the plan and runs it. The transformer plans, and the code does
> the moving. And that's how Snow-Q understands me.

---

**The numbers used (from the spreadsheet model, for "EUROPE, red"):**
- embeddings: EUROPE (1.5, 1.0), red (0.1, −0.3)
- after adding position: EUROPE (2.7, 1.8), red (2.9, 3.3)
- query (from red): (3.92, −0.50); keys: EUROPE (−3.87, 0.81), red (−6.48, 1.69)
- scores ÷ √2: −11.0 and −18.6 → softmax → 100% / 0%
- next-color probabilities: red 37%, blue 29%, green 25%; greedy sequence: EUROPE → red → red → END
- Qwen2.5-0.5B: 896-number embeddings, 24 layers, 14 query heads, vocabulary of 151,936 tokens,
  0.49 billion parameters, run at 4-bit (Q4_K_M) by llama.cpp on the board.
