# 🐾 PetPal — Virtual Pet Game

A browser-based virtual pet game. Adopt a pet, keep it happy, and watch it grow!

---

## 🚀 How to Run

No installation needed. Just serve the files with any static server.

### Option 1 — Python (recommended)
```bash
python -m http.server 3000
```
Then open **http://localhost:3000** in your browser.

### Option 2 — Node.js
```bash
npx serve .
```

### Option 3 — Open directly
Double-click `index.html` — works without a server.

---

## 📁 Project Files

| File | Purpose |
|------|---------|
| `index.html` | App structure and UI |
| `pet.js` | Game logic (stats, actions, levels) |
| `style.css` | Styling and animations |

---

## 🎮 Gameplay Basics

- **Choose a pet** — Cat, Dog, Bunny, or Dragon
- **Name it** and click **Adopt Me!**
- **Keep stats healthy** using the action buttons:
  - 🍖 **Feed** — raises Hunger
  - 🎾 **Play** — raises Happiness (costs Energy)
  - 😴 **Sleep** — restores Energy over time
  - 🛁 **Bath** — boosts Health
  - 🍬 **Treat** — boosts all stats (unlocked at Level 2)
  - 🤗 **Cuddle** — raises Happiness and Health
- **Click your pet** to hear it talk
- **Earn XP** with every action and level up to unlock rewards
- Your pet is **auto-saved** in the browser and persists between sessions

---

## 📊 Stats

| Stat | Decays over time | Critical below |
|------|-----------------|----------------|
| Hunger | Yes (fastest) | 20 |
| Happiness | Yes | 25 |
| Energy | Yes (slowest) | 20 |
| Health | Only when hungry | 25 |

> ⚠️ If stats drop too low, your pet's mood turns **Sick** or **Critical**.

---

## 🏆 Levels

There are **10 levels** (Newborn → Mythic). XP is earned by actions and staying alive. Level 8+ pets lose health more slowly.

