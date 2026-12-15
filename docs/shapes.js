// Ready-made groups of dots. The map goes from -1.5 to 1.5 in both directions.

const noise = () => (Math.random() - 0.5) * 0.25;
const dot = (x, y, group) => ({ x: x + noise(), y: y + noise(), group });
const repeat = (count, make) => Array.from({ length: count }, (_, i) => make(i / (count - 1))).flat();

export const shapes = {
  moons: () =>
    repeat(50, (t) => {
      const angle = Math.PI * t;
      return [
        dot(Math.cos(angle) * 0.85 - 0.4, Math.sin(angle) * 0.85 - 0.2, 1),
        dot(0.4 - Math.cos(angle) * 0.85, 0.2 - Math.sin(angle) * 0.85, -1),
      ];
    }),

  circle: () =>
    repeat(50, (t) => {
      const angle = 2 * Math.PI * t;
      return [
        dot(Math.cos(angle) * 0.3, Math.sin(angle) * 0.3, 1),
        dot(Math.cos(angle) * 1.1, Math.sin(angle) * 1.1, -1),
      ];
    }),

  corners: () =>
    repeat(25, () =>
      [[1, 1], [-1, -1], [1, -1], [-1, 1]].map(([x, y]) =>
        dot(x * (0.35 + Math.random() * 0.7), y * (0.35 + Math.random() * 0.7), x * y),
      ),
    ),
};
