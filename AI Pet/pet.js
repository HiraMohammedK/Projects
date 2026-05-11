const PET_CONFIGS = {
    cat: {
        emoji: '🐱', defaultName: 'Whiskers',
        sounds: ['Meow!', 'Purrrr~', 'Mrow!', '*stretches*', 'Nyaa~', 'Mrrrow!'],
        feedSounds: ['Nom nom nom!', 'Mmmm fish! 🐟', 'Purr... delicious!', 'More please! 😻'],
        playSounds: ['Pounce! 🐾', 'Wheee!', 'Catch me!', '*chases tail*', 'Yay ball!'],
        sleepSounds: ['Zzz...', '*curls up*', 'Mrrr... sleepy', '*purrs softly*'],
        cuddle: ['Purrrr ♥', '*head bumps you*', 'Mrow! ♥', '*kneads happily*'],
        sadSounds: ['Mrrrow... 😿', '*whimpers*', 'I miss you... 😢', 'Meow... 💔'],
        hungrySounds: ['MEOW! Feed me! 🍖', 'My tummy hurts... 😫', 'FOOD! NOW! 😾'],
        sickSounds: ['*coughs*', 'I don\'t feel good... 🤒', 'Mrrr... dizzy'],
    },
    dog: {
        emoji: '🐶', defaultName: 'Biscuit',
        sounds: ['Woof!', 'Arf arf!', 'Bork!', '*wags tail*', 'Yip!', 'WOOF WOOF!'],
        feedSounds: ['WOOF! Food!', 'Om nom nom!', 'Best day ever! 🦴', 'YUMMY!'],
        playSounds: ['FETCH! 🎾', 'Yippee!', '*zooms around*', 'Ball! Ball! Ball!'],
        sleepSounds: ['Zzz...', '*snores*', 'Woof... zzz', '*twitches paw*'],
        cuddle: ['*licks face* 😛', 'Woof! ♥', '*tail wagging intensifies*', 'I love you!'],
        sadSounds: ['*whimpers* 😢', 'Woof... 💔', 'Don\'t leave me...', '*sad puppy eyes*'],
        hungrySounds: ['WOOF! HUNGRY! 🍖', '*stares at food bowl*', 'Feed me pleeeease!'],
        sickSounds: ['*whines*', 'Arf... not feeling good 🤒', '*lies down sadly*'],
    },
    bunny: {
        emoji: '🐰', defaultName: 'Fluffy',
        sounds: ['*sniff sniff*', '*thumps*', '*binkies!*', 'Squeak!', '*nose twitches*'],
        feedSounds: ['*munch munch*', 'Carrot! Yay! 🥕', '*happy binkies*', 'Nom nom!'],
        playSounds: ['*zoomy zoomy*', '*binkies everywhere*', 'Wheee! 🐇', '*leaps around*'],
        sleepSounds: ['*flops over*', 'Zzz...', '*tiny snores*', '*curls into ball*'],
        cuddle: ['*purrs softly*', '*licks hand*', '♥ *flops happily*', '*nuzzles*'],
        sadSounds: ['*hides in corner* 😢', '*thumps sadly*', 'Squeak... 💔'],
        hungrySounds: ['*stares at empty bowl*', 'Squeak! Hungry! 🥕', '*thumps impatiently*'],
        sickSounds: ['*sits hunched*', '*sneezes*', 'Not feeling well... 🤒'],
    },
    dragon: {
        emoji: '🐲', defaultName: 'Ember',
        sounds: ['ROAR!', '*breathes fire*', 'Grrrr~', '*scales shimmer*', 'Rawr!'],
        feedSounds: ['*scorches food* 🔥', 'RAWR! Tasty!', '*fire breath nom*', 'DELICIOUS!'],
        playSounds: ['*flies around* 🐉', 'ROAR! FUN!', '*breathes fire excitedly*', 'WHEEE!'],
        sleepSounds: ['*smoke from nostrils*', 'Zzz... *puff*', '*curls around treasure*'],
        cuddle: ['*gentle fire breath* 🔥', 'Rawr ♥', '*nuzzles carefully*', 'Grr... ♥'],
        sadSounds: ['*sad roar* 😢', '*smoke turns blue*', 'Rawr... 💔', '*droops wings*'],
        hungrySounds: ['ROAR! HUNGRY! 🔥', '*stomach growls like thunder*', 'FEED ME!'],
        sickSounds: ['*weak roar*', '*coughs smoke*', 'Grr... sick 🤒'],
    }
};

const LEVELS = [
    { level: 1, xpNeeded: 0, title: 'Newborn', reward: 'Welcome to the world! 🌟', unlocks: null },
    { level: 2, xpNeeded: 100, title: 'Baby', reward: 'Treat action unlocked! 🍬', unlocks: 'treat' },
    { level: 3, xpNeeded: 250, title: 'Toddler', reward: 'Your pet learned to dance! 💃', unlocks: 'dance' },
    { level: 4, xpNeeded: 450, title: 'Young', reward: 'Bath action mastered! 🛁', unlocks: null },
    { level: 5, xpNeeded: 700, title: 'Playful', reward: 'Your pet is extra energetic! ⚡', unlocks: null },
    { level: 6, xpNeeded: 1000, title: 'Clever', reward: 'Your pet can do tricks! 🎪', unlocks: null },
    { level: 7, xpNeeded: 1400, title: 'Wise', reward: 'Mood swings are calmer now 🧘', unlocks: null },
    { level: 8, xpNeeded: 1900, title: 'Strong', reward: 'Health decays slower! 💪', unlocks: null },
    { level: 9, xpNeeded: 2500, title: 'Legendary', reward: 'Your pet glows with power! ✨', unlocks: null },
    { level: 10, xpNeeded: 3200, title: 'Mythic', reward: 'MAX LEVEL! You\'re a legend! 🏆', unlocks: null },
];

const MOODS = [
    { name: 'Ecstatic', icon: '🤩', bg: 'rgba(251,191,36,0.2)', border: 'rgba(251,191,36,0.5)', minScore: 90 },
    { name: 'Happy', icon: '😊', bg: 'rgba(52,211,153,0.15)', border: 'rgba(52,211,153,0.4)', minScore: 70 },
    { name: 'Content', icon: '😌', bg: 'rgba(96,165,250,0.15)', border: 'rgba(96,165,250,0.4)', minScore: 50 },
    { name: 'Bored', icon: '😐', bg: 'rgba(148,163,184,0.15)', border: 'rgba(148,163,184,0.4)', minScore: 35 },
    { name: 'Sad', icon: '😢', bg: 'rgba(129,140,248,0.2)', border: 'rgba(129,140,248,0.5)', minScore: 20 },
    { name: 'Hungry', icon: '😫', bg: 'rgba(249,115,22,0.2)', border: 'rgba(249,115,22,0.5)', minScore: 10 },
    { name: 'Sick', icon: '🤒', bg: 'rgba(163,230,53,0.15)', border: 'rgba(163,230,53,0.4)', minScore: 5 },
    { name: 'Critical', icon: '💀', bg: 'rgba(239,68,68,0.2)', border: 'rgba(239,68,68,0.5)', minScore: 0 },
];

const RECOMMENDATIONS = [
    { condition: p => p.hunger < 25, priority: 3, icon: '🍖', text: (p) => `${p.name} is starving! Feed them now!`, action: 'feed', type: 'urgent' },
    { condition: p => p.health < 25, priority: 3, icon: '❤️', text: (p) => `${p.name}'s health is critical! Give a bath!`, action: 'bath', type: 'urgent' },
    { condition: p => p.energy < 20, priority: 2, icon: '😴', text: (p) => `${p.name} is exhausted! Let them sleep.`, action: 'sleep', type: 'warning' },
    { condition: p => p.happiness < 25, priority: 2, icon: '😢', text: (p) => `${p.name} is very sad! Play or cuddle them!`, action: 'cuddle', type: 'warning' },
    { condition: p => p.hunger < 50, priority: 1, icon: '🍽️', text: (p) => `${p.name} is getting hungry...`, action: 'feed', type: 'warning' },
    { condition: p => p.happiness < 50, priority: 1, icon: '🎾', text: (p) => `${p.name} wants to play!`, action: 'play', type: 'warning' },
    { condition: p => p.energy < 40, priority: 1, icon: '⚡', text: (p) => `${p.name} is feeling tired.`, action: 'sleep', type: 'warning' },
    { condition: p => p.health < 60, priority: 1, icon: '🛁', text: (p) => `${p.name} could use a bath!`, action: 'bath', type: 'warning' },
    { condition: p => getMoodScore(p) > 80, priority: 0, icon: '🎉', text: (p) => `${p.name} is super happy! Keep it up!`, action: null, type: 'positive' },
    { condition: () => true, priority: 0, icon: '💖', text: (p) => `${p.name} loves you! Give them a cuddle!`, action: 'cuddle', type: 'positive' },
];

let pet = null;
let gameInterval = null;
let dayInterval = null;
let toastTimeout = null;
let bubbleTimeout = null;
let emotionInterval = null;
let isSleeping = false;
let selectedPetType = null;
let actionCooldowns = {};
let currentMoodName = '';
let currentEmotionState = 'idle';
let recommendedAction = null;

document.addEventListener('DOMContentLoaded', () => {
    const saved = localStorage.getItem('petpal_pet');
    if (saved) {
        pet = JSON.parse(saved);
        startPetScreen();
    } else {
        showAdoptionScreen();
    }

    document.querySelectorAll('.pet-card').forEach(card => {
        card.addEventListener('click', () => {
            document.querySelectorAll('.pet-card').forEach(c => c.classList.remove('selected'));
            card.classList.add('selected');
            selectedPetType = card.dataset.pet;
            updateAdoptBtn();
            const input = document.getElementById('pet-name-input');
            if (!input.value.trim()) input.value = PET_CONFIGS[selectedPetType].defaultName;
        });
    });

    document.getElementById('pet-name-input').addEventListener('input', updateAdoptBtn);
    document.getElementById('adopt-btn').addEventListener('click', adoptPet);
    document.getElementById('abandon-btn').addEventListener('click', abandonPet);
    document.getElementById('pet-wrapper').addEventListener('click', petTalk);
});

function updateAdoptBtn() {
    const name = document.getElementById('pet-name-input').value.trim();
    document.getElementById('adopt-btn').disabled = !(selectedPetType && name.length > 0);
}

function adoptPet() {
    const name = document.getElementById('pet-name-input').value.trim();
    if (!selectedPetType || !name) return;
    pet = {
        type: selectedPetType, name, emoji: PET_CONFIGS[selectedPetType].emoji,
        hunger: 80, happiness: 80, energy: 80, health: 100,
        level: 1, xp: 0, daysBorn: 1, adoptedAt: Date.now(), lastSaved: Date.now(),
    };
    savePet();
    startPetScreen();
}

function abandonPet() {
    if (!confirm(`Say goodbye to ${pet.name}? 💔`)) return;
    clearAllIntervals();
    localStorage.removeItem('petpal_pet');
    pet = null; selectedPetType = null; isSleeping = false; currentEmotionState = 'idle';
    document.getElementById('pet-name-input').value = '';
    document.querySelectorAll('.pet-card').forEach(c => c.classList.remove('selected'));
    showAdoptionScreen();
}

function showAdoptionScreen() {
    document.getElementById('adoption-screen').classList.add('active');
    document.getElementById('pet-screen').classList.remove('active');
    document.getElementById('adopt-btn').disabled = true;
}

function startPetScreen() {
    document.getElementById('adoption-screen').classList.remove('active');
    document.getElementById('pet-screen').classList.add('active');
    applyOfflineDecay();
    renderPet();
    updateStats();
    updateMoodAndEmotion();
    updateXPBar();
    updateDayCounter();
    updateRecommendation();
    clearAllIntervals();
    gameInterval = setInterval(gameLoop, 5000);
    dayInterval = setInterval(() => { pet.daysBorn++; updateDayCounter(); savePet(); }, 60000);
    scheduleIdleSound();
}

function clearAllIntervals() {
    clearInterval(gameInterval);
    clearInterval(dayInterval);
    clearInterval(emotionInterval);
    clearInterval(window._sleepInterval);
}

function applyOfflineDecay() {
    if (!pet.lastSaved) return;
    const elapsed = (Date.now() - pet.lastSaved) / 1000;
    const ticks = Math.min(Math.floor(elapsed / 5), 200);
    if (ticks <= 0) return;
    const d = ticks * 0.5;
    pet.hunger = Math.max(0, pet.hunger - d * 0.8);
    pet.happiness = Math.max(0, pet.happiness - d * 0.6);
    pet.energy = Math.max(0, pet.energy - d * 0.4);
    if (pet.hunger < 20) pet.health = Math.max(0, pet.health - d * 0.3);
}

function renderPet() {
    document.getElementById('pet-emoji').textContent = pet.emoji;
    document.getElementById('pet-name-tag').textContent = pet.name;
    updateEnvironment();
}

function updateEnvironment() {
    const h = new Date().getHours();
    const sunMoon = document.getElementById('sun-moon');
    const env = document.getElementById('pet-environment');
    if (h >= 6 && h < 18) {
        sunMoon.textContent = '☀️';
        env.style.background = 'linear-gradient(180deg, #1e3a5f 0%, #2d6a4f 100%)';
    } else if (h >= 18 && h < 21) {
        sunMoon.textContent = '🌅';
        env.style.background = 'linear-gradient(180deg, #7c3aed 0%, #1e3a5f 100%)';
    } else {
        sunMoon.textContent = '🌙';
        env.style.background = 'linear-gradient(180deg, #0f0c29 0%, #1a1a3e 100%)';
    }
}

function updateStats() {
    ['hunger', 'happiness', 'energy', 'health'].forEach(stat => {
        const val = Math.round(pet[stat]);
        document.getElementById(`${stat}-fill`).style.width = `${val}%`;
        document.getElementById(`${stat}-val`).textContent = val;
        const item = document.getElementById(`stat-${stat}`);
        val <= 20 ? item.classList.add('stat-critical') : item.classList.remove('stat-critical');
    });
}

function getMoodScore(p) {
    p = p || pet;
    return p.hunger * 0.3 + p.happiness * 0.4 + p.energy * 0.2 + p.health * 0.1;
}

function getMoodFromScore(score) {
    for (const m of MOODS) if (score >= m.minScore) return m;
    return MOODS[MOODS.length - 1];
}

function updateMoodAndEmotion() {
    const score = getMoodScore();
    const mood = getMoodFromScore(score);
    const badge = document.getElementById('mood-badge');

    document.getElementById('mood-icon').textContent = mood.icon;
    document.getElementById('mood-text').textContent = mood.name;
    badge.style.background = mood.bg;
    badge.style.borderColor = mood.border;

    let newState = 'idle';
    if (isSleeping) {
        newState = 'sleeping';
    } else if (mood.name === 'Sick' || mood.name === 'Critical') {
        newState = 'sick';
    } else if (mood.name === 'Sad' || mood.name === 'Hungry') {
        newState = 'crying';
    } else if (mood.name === 'Ecstatic' || mood.name === 'Happy') {
        newState = 'dancing';
    }

    if (newState !== currentEmotionState) {
        setEmotionState(newState);
    }

    currentMoodName = mood.name;
}

function setEmotionState(state) {
    currentEmotionState = state;
    const emojiEl = document.getElementById('pet-emoji');
    const overlay = document.getElementById('emotion-overlay');

    emojiEl.classList.remove('pet-dancing', 'pet-crying', 'pet-sleeping-anim', 'pet-sick-anim');
    emojiEl.style.animation = '';
    clearInterval(emotionInterval);
    overlay.innerHTML = '';

    switch (state) {
        case 'dancing':
            emojiEl.classList.add('pet-dancing');
            emotionInterval = setInterval(() => spawnEmotionParticle(overlay, ['🎵', '🎶', '⭐', '✨', '💫'], 'musicNote'), 600);
            break;

        case 'crying':
            emojiEl.classList.add('pet-crying');
            emotionInterval = setInterval(() => spawnEmotionParticle(overlay, ['💧', '😢', '💦'], 'tearDrop'), 500);
            break;

        case 'sick':
            emojiEl.classList.add('pet-sick-anim');
            emotionInterval = setInterval(() => spawnEmotionParticle(overlay, ['🤢', '💫', '😵'], 'emotionFloat'), 800);
            break;

        case 'sleeping':
            emojiEl.classList.add('pet-sleeping-anim');
            emotionInterval = setInterval(() => spawnEmotionParticle(overlay, ['💤', 'Zzz', '😴'], 'zzzFloat'), 1200);
            break;

        case 'idle':
        default:
            emojiEl.style.animation = 'petFloat 3s ease-in-out infinite';
            break;
    }
}

function spawnEmotionParticle(container, emojis, animName) {
    const p = document.createElement('div');
    p.className = 'emotion-particle';
    p.textContent = getRandomFrom(emojis);
    p.style.left = `${30 + Math.random() * 40}%`;
    p.style.top = `${20 + Math.random() * 30}%`;
    p.style.animationName = animName;
    p.style.animationDuration = `${1.2 + Math.random() * 0.8}s`;
    container.appendChild(p);
    setTimeout(() => p.remove(), 2500);
}

function updateXPBar() {
    const currentLevel = getLevelData(pet.xp);
    const nextLevel = LEVELS[Math.min(currentLevel.index + 1, LEVELS.length - 1)];
    const prevXP = currentLevel.xpNeeded;
    const nextXP = nextLevel.xpNeeded;
    const progress = currentLevel.index >= LEVELS.length - 1 ? 100 :
        Math.min(100, ((pet.xp - prevXP) / (nextXP - prevXP)) * 100);

    document.getElementById('level-display').textContent = `Lv.${currentLevel.level} ${currentLevel.title}`;
    document.getElementById('xp-display').textContent = currentLevel.index >= LEVELS.length - 1
        ? 'MAX LEVEL 🏆'
        : `${pet.xp - prevXP} / ${nextXP - prevXP} XP`;
    document.getElementById('xp-fill').style.width = `${progress}%`;
}

function getLevelData(xp) {
    let current = LEVELS[0];
    let idx = 0;
    for (let i = 0; i < LEVELS.length; i++) {
        if (xp >= LEVELS[i].xpNeeded) { current = LEVELS[i]; idx = i; }
        else break;
    }
    return { ...current, index: idx };
}

function gainXP(amount) {
    const oldLevel = getLevelData(pet.xp);
    pet.xp += amount;
    const newLevel = getLevelData(pet.xp);

    if (newLevel.level > oldLevel.level) {
        pet.level = newLevel.level;
        showLevelUp(newLevel);
    }
    updateXPBar();
}

function showLevelUp(levelData) {
    document.getElementById('levelup-level').textContent = `Level ${levelData.level} — ${levelData.title}`;
    document.getElementById('levelup-reward').textContent = levelData.reward;
    document.getElementById('levelup-modal').classList.add('show');
    spawnParticles(['⭐', '🌟', '✨', '🎉', '💫', '🏆'], 20);
    showToast(`🎉 LEVEL UP! You're now Level ${levelData.level}!`);
}

function closeLevelUp() {
    document.getElementById('levelup-modal').classList.remove('show');
}

function updateDayCounter() {
    document.getElementById('day-count').textContent = `Day ${pet.daysBorn}`;
}

function updateRecommendation() {
    const bar = document.getElementById('recommendation-bar');
    const icon = document.getElementById('rec-icon');
    const text = document.getElementById('rec-text');
    const actBtn = document.getElementById('rec-action-btn');

    let best = null;
    for (const rec of RECOMMENDATIONS) {
        if (rec.condition(pet)) {
            if (!best || rec.priority > best.priority) best = rec;
        }
    }

    if (!best) return;

    icon.textContent = best.icon;
    text.textContent = best.text(pet);
    recommendedAction = best.action;

    bar.className = 'recommendation-bar ' + (best.type || '');
    actBtn.classList.toggle('hidden', !best.action);
}

function doRecommendedAction() {
    if (recommendedAction) petAction(recommendedAction);
}

function gameLoop() {
    if (isSleeping) return;

    const healthDecayMult = pet.level >= 8 ? 0.5 : 1;

    pet.hunger = Math.max(0, pet.hunger - 0.8);
    pet.happiness = Math.max(0, pet.happiness - 0.5);
    pet.energy = Math.max(0, pet.energy - 0.3);

    if (pet.hunger < 20)
        pet.health = Math.max(0, pet.health - 0.4 * healthDecayMult);
    else if (pet.hunger > 60 && pet.happiness > 60)
        pet.health = Math.min(100, pet.health + 0.1);

    updateStats();
    updateMoodAndEmotion();
    updateRecommendation();

    gainXP(1);

    const cfg = PET_CONFIGS[pet.type];
    if (pet.hunger <= 10 && Math.random() < 0.4)
        showBubble(getRandomFrom(cfg.hungrySounds));
    else if (pet.happiness <= 10 && Math.random() < 0.3)
        showBubble(getRandomFrom(cfg.sadSounds));
    else if (pet.health <= 20 && Math.random() < 0.3)
        showBubble(getRandomFrom(cfg.sickSounds));

    savePet();
}

function petAction(action) {
    if (isSleeping && action !== 'sleep') {
        showToast('Shh! Your pet is sleeping! 😴');
        return;
    }

    const now = Date.now();
    if (now - (actionCooldowns[action] || 0) < 1500) return;
    actionCooldowns[action] = now;

    const btnMap = { feed: 'btn-feed', play: 'btn-play', sleep: 'btn-sleep', bath: 'btn-bath', treat: 'btn-treat', cuddle: 'btn-cuddle' };
    const btn = document.getElementById(btnMap[action]);
    if (btn) { btn.classList.add('cooldown'); setTimeout(() => btn.classList.remove('cooldown'), 1500); }

    const cfg = PET_CONFIGS[pet.type];

    switch (action) {
        case 'feed':
            if (pet.hunger >= 100) { showToast(`${pet.name} is already full! 🍽️`); return; }
            pet.hunger = Math.min(100, pet.hunger + 20);
            pet.happiness = Math.min(100, pet.happiness + 5);
            gainXP(5);
            showToast(`${pet.name} loved the food! 🍖`);
            showBubble(getRandomFrom(cfg.feedSounds));
            triggerActionAnim('jump');
            spawnParticles(['🍖', '✨', '⭐'], 5);
            break;

        case 'play':
            if (pet.energy < 15) { showToast(`${pet.name} is too tired to play! 😴`); return; }
            pet.happiness = Math.min(100, pet.happiness + 25);
            pet.energy = Math.max(0, pet.energy - 10);
            pet.hunger = Math.max(0, pet.hunger - 5);
            gainXP(10);
            showToast(`${pet.name} had so much fun! 🎾`);
            showBubble(getRandomFrom(cfg.playSounds));
            triggerActionAnim('spin');
            spawnParticles(['🎾', '⭐', '🌟', '✨'], 8);
            break;

        case 'sleep':
            isSleeping ? wakeUp() : goToSleep();
            return;

        case 'bath':
            pet.health = Math.min(100, pet.health + 20);
            pet.happiness = Math.min(100, pet.happiness + 5);
            gainXP(8);
            showToast(`${pet.name} is squeaky clean! 🛁`);
            showBubble('Splish splash! ✨');
            triggerActionAnim('shake');
            spawnParticles(['💧', '✨', '🫧', '⭐'], 6);
            break;

        case 'treat':
            pet.hunger = Math.min(100, pet.hunger + 10);
            pet.happiness = Math.min(100, pet.happiness + 15);
            pet.energy = Math.min(100, pet.energy + 10);
            pet.health = Math.min(100, pet.health + 5);
            gainXP(15);
            showToast(`${pet.name} got a special treat! 🍬`);
            showBubble('Best. Day. EVER! 🎉');
            triggerActionAnim('jump');
            spawnParticles(['🍬', '🌟', '✨', '⭐', '🎉', '💫'], 12);
            break;

        case 'cuddle':
            pet.happiness = Math.min(100, pet.happiness + 20);
            pet.health = Math.min(100, pet.health + 5);
            gainXP(8);
            showToast(`${pet.name} loves the cuddles! 🤗`);
            showBubble(getRandomFrom(cfg.cuddle));
            triggerActionAnim('jump');
            spawnParticles(['❤️', '💕', '💗', '💖', '✨'], 8);
            break;
    }

    updateStats();
    updateMoodAndEmotion();
    updateRecommendation();
    savePet();
}

function goToSleep() {
    isSleeping = true;
    const cfg = PET_CONFIGS[pet.type];
    setEmotionState('sleeping');
    showBubble(getRandomFrom(cfg.sleepSounds));
    showToast(`${pet.name} is sleeping... 💤`);

    const env = document.getElementById('pet-environment');
    if (!document.getElementById('sleeping-overlay')) {
        const overlay = document.createElement('div');
        overlay.className = 'sleeping-overlay';
        overlay.id = 'sleeping-overlay';
        overlay.textContent = '💤 💤 💤';
        env.appendChild(overlay);
    }

    document.getElementById('btn-sleep').querySelector('.action-label').textContent = 'Wake Up';
    document.getElementById('btn-sleep').querySelector('.action-icon').textContent = '⏰';

    window._sleepInterval = setInterval(() => {
        if (!isSleeping) { clearInterval(window._sleepInterval); return; }
        pet.energy = Math.min(100, pet.energy + 3);
        pet.health = Math.min(100, pet.health + 0.5);
        gainXP(2);
        updateStats();
        savePet();
    }, 2000);
}

function wakeUp() {
    isSleeping = false;
    clearInterval(window._sleepInterval);
    document.getElementById('sleeping-overlay')?.remove();
    document.getElementById('btn-sleep').querySelector('.action-label').textContent = 'Sleep';
    document.getElementById('btn-sleep').querySelector('.action-icon').textContent = '😴';
    showToast(`${pet.name} woke up refreshed! ⚡`);
    showBubble('Good morning! ✨');
    triggerActionAnim('jump');
    spawnParticles(['⭐', '✨', '💫'], 5);
    updateMoodAndEmotion();
}

function petTalk() {
    if (isSleeping) { showToast('Shh! Sleeping... 😴'); return; }
    const cfg = PET_CONFIGS[pet.type];
    const mood = getMoodFromScore(getMoodScore());
    let line;
    if (mood.name === 'Hungry' || mood.name === 'Critical') line = getRandomFrom(cfg.hungrySounds);
    else if (mood.name === 'Sad') line = getRandomFrom(cfg.sadSounds);
    else if (mood.name === 'Sick') line = getRandomFrom(cfg.sickSounds);
    else line = getRandomFrom(cfg.sounds);
    showBubble(line);
    triggerActionAnim('jump');
}

function triggerActionAnim(type) {

    if (['dancing', 'crying', 'sick', 'sleeping'].includes(currentEmotionState)) return;
    const emojiEl = document.getElementById('pet-emoji');
    emojiEl.style.animation = 'none';
    void emojiEl.offsetWidth;
    const map = { jump: 'petJump 0.6s ease-in-out', shake: 'petShake 0.5s ease-in-out', spin: 'petSpin 0.7s ease-in-out' };
    emojiEl.style.animation = map[type] || '';
    setTimeout(() => {
        if (currentEmotionState === 'idle') emojiEl.style.animation = 'petFloat 3s ease-in-out infinite';
    }, 800);
}

function showBubble(text) {
    clearTimeout(bubbleTimeout);
    const bubble = document.getElementById('pet-bubble');
    bubble.textContent = text;
    bubble.classList.add('visible');
    bubbleTimeout = setTimeout(() => bubble.classList.remove('visible'), 3500);
}

function showToast(message) {
    clearTimeout(toastTimeout);
    const toast = document.getElementById('message-toast');
    toast.textContent = message;
    toast.classList.add('show');
    toastTimeout = setTimeout(() => toast.classList.remove('show'), 2800);
}

function spawnParticles(emojis, count) {
    const container = document.getElementById('particles-container');
    const petWrapper = document.getElementById('pet-wrapper');
    const rect = petWrapper.getBoundingClientRect();
    for (let i = 0; i < count; i++) {
        setTimeout(() => {
            const p = document.createElement('div');
            p.className = 'particle';
            p.textContent = getRandomFrom(emojis);
            p.style.left = `${rect.left + rect.width / 2 + (Math.random() - 0.5) * 120}px`;
            p.style.top = `${rect.top + rect.height / 2 + (Math.random() - 0.5) * 70}px`;
            p.style.animationDuration = `${0.8 + Math.random() * 0.8}s`;
            p.style.animationDelay = `${Math.random() * 0.3}s`;
            container.appendChild(p);
            setTimeout(() => p.remove(), 2000);
        }, i * 80);
    }
}

function scheduleIdleSound() {
    const delay = 12000 + Math.random() * 18000;
    setTimeout(() => {
        if (pet && !isSleeping) {
            const cfg = PET_CONFIGS[pet.type];
            const mood = getMoodFromScore(getMoodScore());
            let pool;
            if (mood.name === 'Hungry' || mood.name === 'Critical') pool = cfg.hungrySounds;
            else if (mood.name === 'Sad') pool = cfg.sadSounds;
            else if (mood.name === 'Sick') pool = cfg.sickSounds;
            else pool = cfg.sounds;
            if (Math.random() < 0.6) showBubble(getRandomFrom(pool));
        }
        scheduleIdleSound();
    }, delay);
}

function savePet() {
    if (!pet) return;
    pet.lastSaved = Date.now();
    localStorage.setItem('petpal_pet', JSON.stringify(pet));
}

window.addEventListener('beforeunload', savePet);

function getRandomFrom(arr) { return arr[Math.floor(Math.random() * arr.length)]; }
