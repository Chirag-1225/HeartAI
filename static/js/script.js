const cards = document.querySelectorAll('.stat-card, .graph-card, .content-card');
cards.forEach((card) => {
  card.addEventListener('mousemove', (event) => {
    const rect = card.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    card.style.background = `radial-gradient(circle at ${x}px ${y}px, rgba(66,232,255,0.14), rgba(255,255,255,0.08) 38%)`;
  });
  card.addEventListener('mouseleave', () => {
    card.style.background = '';
  });
});
