// 푸터 연도 자동 표시
document.getElementById("year").textContent = new Date().getFullYear();

// 스크롤 시 섹션이 부드럽게 나타나는 효과
const observer = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible");
        observer.unobserve(entry.target);
      }
    });
  },
  { threshold: 0.12 }
);

document.querySelectorAll(".reveal").forEach((el) => observer.observe(el));
