import { STEMS, STEM_HEX } from '../utils/constants';

export default function Legend({ stemVisible, onToggle }) {
  return (
    <div className="legend">
      <h2>Stems</h2>
      {STEMS.map(stem => (
        <div
          key={stem}
          className="legend-item"
          style={{ opacity: stemVisible[stem] ? 1 : 0.3 }}
          onClick={() => onToggle(stem)}
        >
          <div className="legend-swatch" style={{ background: STEM_HEX[stem] }} />
          <span style={{ textDecoration: stemVisible[stem] ? 'none' : 'line-through' }}>
            {stem.charAt(0).toUpperCase() + stem.slice(1)}
          </span>
        </div>
      ))}
    </div>
  );
}
