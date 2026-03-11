import * as THREE from 'three';

export const STEMS = ['drums', 'bass', 'other', 'vocals'];

export const STEM_COLORS = {
  drums:  new THREE.Color('#FF3366'),
  bass:   new THREE.Color('#FF6633'),
  vocals: new THREE.Color('#33CCFF'),
  other:  new THREE.Color('#9933FF'),
};

export const STEM_HEX = {
  drums: '#FF3366',
  bass: '#FF6633',
  vocals: '#33CCFF',
  other: '#9933FF',
};

export const FRAME_SIZE = 2048;
export const HOP_SIZE = 512;
export const SR = 44100;
export const SILENCE_THRESHOLD = 0.01;

export const NOTE_NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
export const CIRCLE_OF_FIFTHS_ORDER = ['C','G','D','A','E','B','F#','C#','G#','D#','A#','F'];

export const CHORD_INTERVALS = {
  'maj': [0,4,7], 'min': [0,3,7], 'dim': [0,3,6], 'aug': [0,4,8],
  'dom7': [0,4,7,10], 'maj7': [0,4,7,11], 'min7': [0,3,7,10],
  '7': [0,4,7,10], 'sus4': [0,5,7], 'sus2': [0,2,7],
  'min7b5': [0,3,6,10], 'dim7': [0,3,6,9],
};

export const CHORD_DISSONANCE = {
  'maj': 0.1, 'min': 0.15, 'sus4': 0.2, 'sus2': 0.2,
  'maj7': 0.35, 'dom7': 0.4, '7': 0.4, 'min7': 0.45,
  'aug': 0.6, 'dim': 0.65, 'min7b5': 0.75, 'dim7': 0.85,
};

export const COF_POSITION = {};
NOTE_NAMES.forEach((note, i) => {
  COF_POSITION[i] = CIRCLE_OF_FIFTHS_ORDER.indexOf(note);
});
