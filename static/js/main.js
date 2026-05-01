// main.js: animate cards
document.addEventListener("DOMContentLoaded", function(){
  const cards = document.querySelectorAll(".card");
  cards.forEach((c,i) => setTimeout(()=> c.classList.add("show"), i*80));
});
