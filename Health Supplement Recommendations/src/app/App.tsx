import { useState, useRef, useEffect, useCallback } from "react";
import { Send, Sparkles, Leaf, Star, Info, AlertCircle, Loader2, Pill } from "lucide-react";

// ── Types ──────────────────────────────────────────────

type CollectStep =
  | "ask_age_gender"
  | "ask_conditions"
  | "ask_medications"
  | "ask_nutrients"
  | "recommending";

interface Profile {
  ageGender: string;
  conditions: string;
  medications: string;
  nutrients: string;
  concern: string;
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  products?: Product[];
}

interface Product {
  id: string;
  name: string;
  brand: string;
  category: string;
  categoryColor: string;
  rating: number;
  reviewCount: number;
  keyIngredients: string[];
  benefit: string;
  dosage: string;
  caution: string;
  price: string;
  badge?: string;
  warning?: string;
}

// ── Product DB ─────────────────────────────────────────

const PRODUCTS: Record<string, Product[]> = {
  피로: [
    {
      id: "p1", name: "활력 비타민 B 컴플렉스", brand: "녹십자웰빙",
      category: "에너지·활력", categoryColor: "#fb923c",
      rating: 4.8, reviewCount: 2341,
      keyIngredients: ["비타민B1", "비타민B6", "비타민B12", "엽산"],
      benefit: "에너지 대사를 활성화하고 만성 피로를 개선합니다",
      dosage: "1일 1회 1정, 식후 복용",
      caution: "임산부 과다복용 주의",
      price: "28,900원", badge: "베스트셀러",
    },
    {
      id: "p2", name: "코엔자임Q10 100mg", brand: "한미헬스케어",
      category: "항산화·활력", categoryColor: "#f472b6",
      rating: 4.6, reviewCount: 1892,
      keyIngredients: ["코엔자임Q10", "비타민E", "셀레늄"],
      benefit: "세포 에너지 생산을 돕고 항산화 작용으로 피로를 줄입니다",
      dosage: "1일 1회 1정, 식사와 함께",
      caution: "혈액응고제 복용 중 의사 상담 필요",
      price: "42,000원",
    },
    {
      id: "p3", name: "홍삼정 에브리타임", brand: "정관장",
      category: "면역·활력", categoryColor: "#34d399",
      rating: 4.9, reviewCount: 15820,
      keyIngredients: ["홍삼 농축액 1000mg", "진세노사이드 Rg1+Rb1+Rg3"],
      benefit: "면역력 강화와 피로 회복에 탁월한 효과",
      dosage: "1일 1포, 물 없이 직접 섭취",
      caution: "혈압약 복용 중 의사 상담",
      price: "89,000원", badge: "KF인증",
    },
  ],
  면역: [
    {
      id: "p4", name: "비타민C 1000mg 고함량", brand: "뉴트리원",
      category: "면역·항산화", categoryColor: "#facc15",
      rating: 4.7, reviewCount: 8921,
      keyIngredients: ["비타민C 1000mg", "아연", "셀레늄"],
      benefit: "면역세포 활성화 및 항산화 작용으로 질병 예방",
      dosage: "1일 1정, 식후 복용",
      caution: "신장결석 병력자 주의",
      price: "19,900원", badge: "가성비 최고",
    },
    {
      id: "p5", name: "아연+비타민D3 복합", brand: "종근당건강",
      category: "면역·뼈건강", categoryColor: "#60a5fa",
      rating: 4.5, reviewCount: 3241,
      keyIngredients: ["아연 12mg", "비타민D3 2000IU", "비타민K2"],
      benefit: "면역 기능 강화와 뼈 밀도 유지",
      dosage: "1일 1정, 아침 식사 후",
      caution: "고칼슘혈증 환자 복용 금지",
      price: "24,500원",
    },
  ],
  수면: [
    {
      id: "p6", name: "마그네슘 글리시네이트", brand: "네이처메이드",
      category: "수면·스트레스", categoryColor: "#a78bfa",
      rating: 4.8, reviewCount: 5623,
      keyIngredients: ["마그네슘 글리시네이트 400mg", "L-테아닌", "비타민B6"],
      benefit: "근육 이완과 신경 안정으로 수면의 질 향상",
      dosage: "취침 1시간 전 1정",
      caution: "신장 기능 저하자 주의",
      price: "35,000원", badge: "전문가 추천",
    },
    {
      id: "p7", name: "GABA 자연 수면", brand: "솔가",
      category: "수면지원", categoryColor: "#818cf8",
      rating: 4.4, reviewCount: 2180,
      keyIngredients: ["GABA 250mg", "발레리안 뿌리 추출물", "홉"],
      benefit: "자연 수면 유도 및 수면 지속 시간 개선",
      dosage: "취침 30분~1시간 전 2정",
      caution: "진정제 복용 중 병용 금지",
      price: "31,000원",
    },
  ],
  관절: [
    {
      id: "p8", name: "보스웰리아 & 글루코사민", brand: "유한양행",
      category: "관절·연골", categoryColor: "#f472b6",
      rating: 4.6, reviewCount: 4512,
      keyIngredients: ["보스웰리아 추출물 100mg", "글루코사민 1500mg", "MSM"],
      benefit: "연골 보호 및 관절 염증 감소, 운동성 향상",
      dosage: "1일 3정 분할 복용, 식사와 함께",
      caution: "조개류 알레르기 주의",
      price: "38,900원", badge: "관절 1위",
    },
  ],
  소화: [
    {
      id: "p9", name: "프로바이오틱스 100억", brand: "일동제약",
      category: "장건강·소화", categoryColor: "#60a5fa",
      rating: 4.7, reviewCount: 9834,
      keyIngredients: ["유산균 100억 CFU", "프리바이오틱스", "아연"],
      benefit: "장내 유익균 증식, 소화 개선 및 면역 강화",
      dosage: "1일 1회 1정, 공복 또는 식사 30분 전",
      caution: "냉장 보관 필수",
      price: "29,000원", badge: "장건강 1위",
    },
  ],
  혈당: [
    {
      id: "p10", name: "여주·바나바 혈당 케어", brand: "CJ웰케어",
      category: "혈당조절", categoryColor: "#34d399",
      rating: 4.5, reviewCount: 3201,
      keyIngredients: ["여주 추출물 500mg", "바나바 잎 추출물", "크롬"],
      benefit: "식후 혈당 상승 억제 및 인슐린 감수성 개선",
      dosage: "식사 30분 전 1정",
      caution: "당뇨 약물 복용 중 의사 상담 필수",
      price: "33,500원",
    },
  ],
};

// ── Conversation engine ────────────────────────────────

const AI_QUESTIONS: Record<CollectStep, string> = {
  ask_age_gender:
    "먼저 몇 가지 정보를 알아야 정확하게 추천해 드릴 수 있어요.\n\n**나이와 성별**을 알려주세요. (예: 35세 여성, 만 42세 남자)",
  ask_conditions:
    "감사해요! 다음으로 **기저질환**이 있으신가요?\n\n당뇨, 고혈압, 신장질환, 심장질환 등 있으시면 알려주세요. 없으시면 '없음'이라고 입력해 주세요.",
  ask_medications:
    "알겠습니다. 현재 **복용 중인 약**이 있으신가요?\n\n일부 건강기능식품은 약물과 상호작용할 수 있어서요. 없으시면 '없음'이라고 입력해 주세요.",
  ask_nutrients:
    "마지막으로, 평소 **부족하다고 느끼거나 검사에서 부족하다고 나온 영양소**가 있으신가요?\n\n비타민D, 철분, 마그네슘, 오메가3 등 — 모르시면 '모름'이라고 입력해 주세요.",
  recommending: "",
};

// 한 메시지에서 프로필 필드를 최대한 추출
function parseProfileFields(text: string): Partial<Omit<Profile, "concern">> {
  const result: Partial<Omit<Profile, "concern">> = {};
  const parts = text.split(/[,，\n·]/).map((s) => s.trim()).filter(Boolean);

  const ageGenderParts: string[] = [];

  for (const part of parts) {
    // 나이
    const hasAge = /\d{1,3}\s*(?:세|살)/.test(part);
    // 성별
    const hasGender = /(남성|여성|남자|여자|기타)/.test(part);

    if (hasAge || hasGender) {
      ageGenderParts.push(part);
      continue;
    }

    // 기저질환
    if (/기저질환|질환|병력/.test(part)) {
      const val = part.replace(/기저질환\s*[:：]?\s*/, "").trim();
      result.conditions = val || part;
      continue;
    }

    // 복용약
    if (/복용|복약|먹는\s*약/.test(part)) {
      const val = part.replace(/복용\s*(?:중인\s*)?(?:약\s*)?[:：]?\s*/, "").trim();
      result.medications = val || part;
      continue;
    }

    // 영양소
    const nutrientKeywords = ["비타민", "철분", "칼슘", "마그네슘", "오메가", "아연", "엽산", "영양", "부족", "모름"];
    if (nutrientKeywords.some((k) => part.includes(k))) {
      result.nutrients = (result.nutrients ? result.nutrients + ", " : "") + part;
      continue;
    }

    // "없음" 단독 → 기저질환 없음 또는 복용약 없음으로 순서대로 채움
    if (/^없음$|^없어요$|^없습니다$/.test(part)) {
      if (!result.conditions) result.conditions = "없음";
      else if (!result.medications) result.medications = "없음";
    }
  }

  if (ageGenderParts.length > 0) {
    result.ageGender = ageGenderParts.join(", ");
  }

  return result;
}

// 아직 수집 안 된 다음 필드 반환
function getNextMissing(p: Partial<Profile>): CollectStep | null {
  if (!p.ageGender) return "ask_age_gender";
  if (!p.conditions) return "ask_conditions";
  if (!p.medications) return "ask_medications";
  if (!p.nutrients) return "ask_nutrients";
  return null;
}

const pickProducts = (concern: string, profile: Profile): Product[] => {
  const c = concern.toLowerCase();
  const meds = profile.medications.toLowerCase();
  let base: Product[] = [];

  if (c.includes("피로") || c.includes("에너지") || c.includes("활력") || c.includes("집중")) base = PRODUCTS.피로;
  else if (c.includes("면역") || c.includes("감기") || c.includes("면역력")) base = PRODUCTS.면역;
  else if (c.includes("수면") || c.includes("잠") || c.includes("불면")) base = PRODUCTS.수면;
  else if (c.includes("관절") || c.includes("무릎") || c.includes("뼈")) base = PRODUCTS.관절;
  else if (c.includes("소화") || c.includes("장") || c.includes("변비")) base = PRODUCTS.소화;
  else if (c.includes("혈당") || c.includes("혈압") || c.includes("당뇨")) base = PRODUCTS.혈당;
  else base = PRODUCTS.피로;

  return base.map((p) => {
    const warnings: string[] = [];
    if (meds.includes("혈액응고제") || meds.includes("와파린")) {
      if (p.name.includes("홍삼") || p.keyIngredients.some(i => i.includes("오메가"))) {
        warnings.push("복용 중인 혈액응고제와 상호작용 가능 — 의사 상담 후 복용");
      }
    }
    if (meds.includes("혈압약") && p.name.includes("홍삼")) {
      warnings.push("혈압약 복용 중 — 복용량 조절 및 의사 확인 필요");
    }
    if ((profile.conditions.includes("신장") || profile.conditions.includes("콩팥")) && p.caution.includes("신장")) {
      warnings.push("신장질환 병력 — 복용 전 전문의 확인 필수");
    }
    return warnings.length > 0 ? { ...p, warning: warnings[0] } : p;
  });
};

const buildRecommendation = (profile: Profile): { text: string; products: Product[] } => {
  const products = pickProducts(profile.concern, profile);
  const concern = profile.concern;
  const c = concern.toLowerCase();

  const hasMedWarning = products.some(p => p.warning);
  const warningNote = hasMedWarning
    ? "\n\n⚠️ 복용 중인 약물과 상호작용이 우려되는 제품에는 경고를 표시해 두었습니다. 해당 제품은 반드시 의사 또는 약사와 상담 후 복용하세요."
    : "";

  const nutrientNote = profile.nutrients && profile.nutrients !== "모름"
    ? `\n\n입력하신 부족 영양소(${profile.nutrients})도 함께 고려하여 선별했습니다.`
    : "";

  let intro = "";
  if (c.includes("피로") || c.includes("에너지")) {
    intro = `**${profile.ageGender}** 기준으로, 피로 및 에너지 부족에 효과적인 제품을 추천해 드려요.\n\n만성 피로의 주요 원인은 비타민 B군 결핍, 코엔자임Q10 부족, 스트레스성 부신 피로입니다. 아래 제품들이 임상적으로 효과가 확인된 옵션입니다.`;
  } else if (c.includes("면역")) {
    intro = `**${profile.ageGender}** 기준으로, 면역력 강화에 도움되는 제품을 추천해 드려요.\n\n비타민C, 아연, 비타민D는 면역 세포 활성화에 핵심적인 역할을 합니다.`;
  } else if (c.includes("수면") || c.includes("잠")) {
    intro = `**${profile.ageGender}** 기준으로, 수면의 질 개선에 효과적인 제품을 추천해 드려요.\n\n마그네슘은 근육 이완과 신경 안정, GABA는 자연적인 진정 작용을 합니다.`;
  } else if (c.includes("관절")) {
    intro = `**${profile.ageGender}** 기준으로, 관절 건강을 위한 제품을 추천해 드려요.\n\n글루코사민과 보스웰리아 조합이 연골 보호와 염증 감소에 가장 효과적으로 알려져 있습니다.`;
  } else if (c.includes("소화") || c.includes("장")) {
    intro = `**${profile.ageGender}** 기준으로, 장 건강 개선에 도움되는 제품을 추천해 드려요.\n\n100억 CFU 이상의 프로바이오틱스가 임상적으로 효과가 검증되어 있습니다.`;
  } else {
    intro = `**${profile.ageGender}** 기준으로, 말씀하신 건강 고민에 맞는 제품을 추천해 드려요.`;
  }

  return {
    text: intro + nutrientNote + warningNote,
    products,
  };
};

// ── UI Components ──────────────────────────────────────

function StarRating({ rating }: { rating: number }) {
  return (
    <div className="flex items-center gap-0.5">
      {[1, 2, 3, 4, 5].map((s) => (
        <Star key={s} className={`w-3 h-3 ${s <= Math.floor(rating) ? "fill-[#facc15] text-[#facc15]" : "text-muted-foreground/30"}`} />
      ))}
    </div>
  );
}

function ProductCard({ product }: { product: Product }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-2xl border border-border bg-card overflow-hidden transition-colors hover:border-primary/25">
      <div className="p-4">
        {product.warning && (
          <div className="flex items-start gap-2 px-3 py-2 rounded-xl bg-destructive/10 border border-destructive/20 mb-3">
            <AlertCircle className="w-3.5 h-3.5 text-destructive shrink-0 mt-0.5" />
            <p className="text-xs text-destructive leading-snug">{product.warning}</p>
          </div>
        )}
        <div className="flex items-start justify-between gap-3 mb-2">
          <div className="flex-1 min-w-0">
            <div className="flex flex-wrap gap-1.5 mb-1">
              <span className="text-xs font-medium px-2 py-0.5 rounded-full" style={{ backgroundColor: `${product.categoryColor}18`, color: product.categoryColor, border: `1px solid ${product.categoryColor}28` }}>
                {product.category}
              </span>
              {product.badge && (
                <span className="text-xs font-medium px-2 py-0.5 rounded-full bg-primary/12 text-primary border border-primary/22">{product.badge}</span>
              )}
            </div>
            <p className="text-xs text-muted-foreground">{product.brand}</p>
            <h4 className="font-semibold text-foreground text-sm leading-snug mt-0.5">{product.name}</h4>
          </div>
          <p className="text-primary font-bold text-sm shrink-0">{product.price}</p>
        </div>
        <div className="flex items-center gap-2 mb-2">
          <StarRating rating={product.rating} />
          <span className="text-xs text-primary font-medium">{product.rating}</span>
          <span className="text-xs text-muted-foreground">({product.reviewCount.toLocaleString()})</span>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed mb-3">{product.benefit}</p>
        <div className="flex flex-wrap gap-1.5 mb-3">
          {product.keyIngredients.slice(0, 3).map((i) => (
            <span key={i} className="text-xs px-2 py-0.5 rounded-lg bg-muted text-muted-foreground border border-border">{i}</span>
          ))}
        </div>
        <button onClick={() => setOpen(!open)} className="flex items-center gap-1 text-xs text-accent hover:text-accent/80 transition-colors">
          <Info className="w-3 h-3" />
          {open ? "접기" : "복용법 · 주의사항"}
        </button>
      </div>
      {open && (
        <div className="px-4 pb-4 pt-3 border-t border-border/50 space-y-2">
          <div>
            <p className="text-xs font-medium text-muted-foreground mb-0.5">복용 방법</p>
            <p className="text-xs text-foreground">{product.dosage}</p>
          </div>
          <div>
            <p className="text-xs font-medium text-muted-foreground mb-0.5">주의 사항</p>
            <p className="text-xs text-foreground/75">{product.caution}</p>
          </div>
        </div>
      )}
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="flex gap-3 items-start">
      <div className="w-7 h-7 rounded-xl bg-primary/15 border border-primary/25 flex items-center justify-center shrink-0 mt-0.5">
        <Loader2 className="w-3.5 h-3.5 text-primary animate-spin" />
      </div>
      <div className="bg-card border border-border rounded-2xl rounded-tl-sm px-4 py-3 flex items-center gap-1.5">
        {[0, 1, 2].map((i) => (
          <span key={i} className="w-1.5 h-1.5 rounded-full bg-primary/50 animate-bounce" style={{ animationDelay: `${i * 0.15}s`, animationDuration: "0.8s" }} />
        ))}
      </div>
    </div>
  );
}

function AssistantMessage({ message }: { message: Message }) {
  return (
    <div className="flex gap-3 items-start">
      <div className="w-7 h-7 rounded-xl bg-primary/15 border border-primary/25 flex items-center justify-center shrink-0 mt-0.5">
        <Sparkles className="w-3.5 h-3.5 text-primary" />
      </div>
      <div className="flex-1 min-w-0 space-y-3">
        <div className="text-sm text-foreground leading-relaxed whitespace-pre-line" style={{ fontFamily: "'Noto Sans KR', sans-serif" }}>
          {message.content.split(/(\*\*[^*]+\*\*)/).map((part, i) =>
            part.startsWith("**") && part.endsWith("**")
              ? <strong key={i} className="font-semibold text-foreground">{part.slice(2, -2)}</strong>
              : <span key={i}>{part}</span>
          )}
        </div>
        {message.products && message.products.length > 0 && (
          <div className="space-y-3 max-w-md">
            <p className="text-xs text-muted-foreground flex items-center gap-1.5">
              <Pill className="w-3.5 h-3.5" />
              맞춤 추천 제품 {message.products.length}개
            </p>
            {message.products.map((p) => <ProductCard key={p.id} product={p} />)}
          </div>
        )}
      </div>
    </div>
  );
}

function UserMessage({ message }: { message: Message }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[75%] px-4 py-2.5 rounded-2xl rounded-tr-sm bg-primary text-primary-foreground text-sm leading-relaxed" style={{ fontFamily: "'Noto Sans KR', sans-serif" }}>
        {message.content}
      </div>
    </div>
  );
}

// ── Main ───────────────────────────────────────────────

const SUGGESTIONS = [
  "항상 피곤하고 에너지가 없어요",
  "면역력을 높이고 싶어요",
  "잠을 잘 못 자요",
  "관절이 뻐근해요",
  "소화가 잘 안 돼요",
  "혈당 관리가 필요해요",
];

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [typing, setTyping] = useState(false);
  const [step, setStep] = useState<CollectStep | null>(null);
  const [profile, setProfile] = useState<Partial<Profile>>({});
  const bottomRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const hasMessages = messages.length > 0;

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, typing]);

  // Auto-resize textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 160) + "px";
  }, [input]);

  const pushAI = useCallback((content: string, products?: Product[]) => {
    setMessages((prev) => [
      ...prev,
      { id: Date.now().toString(), role: "assistant", content, products },
    ]);
  }, []);

  // 대화 히스토리를 백엔드 형식으로 변환
  const buildHistory = useCallback((msgs: Message[]) =>
    msgs.map((m) => ({ role: m.role, content: m.content })),
  []);

  const handleSend = useCallback(async (text: string) => {
    if (!text.trim() || typing) return;
    const trimmed = text.trim();
    setInput("");

    const userMsg: Message = { id: Date.now().toString(), role: "user", content: trimmed };
    setMessages((prev) => [...prev, userMsg]);
    setTyping(true);

    // 프로필 필드 파싱 (단계 관리용)
    if (step !== "recommending") {
      const extracted = parseProfileFields(trimmed);
      const merged: Partial<Profile> = {
        concern: profile.concern ?? trimmed,
        ...profile,
        ...extracted,
      };
      if (!merged.concern) merged.concern = trimmed;
      setProfile(merged);

      const missing = getNextMissing(merged);
      if (missing === null) setStep("recommending");
      else setStep(missing);
    }

    try {
      const history = buildHistory([...messages, userMsg]);
      const res = await fetch(`http://${window.location.hostname}:8000/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: history, max_new_tokens: 400, temperature: 0.15 }),
      });

      if (!res.ok) throw new Error(`서버 오류: ${res.status}`);
      const data = await res.json();

      setTyping(false);
      pushAI(data.response);
    } catch (err) {
      setTyping(false);
      pushAI(
        "⚠️ 백엔드 서버에 연결할 수 없습니다.\n\n`backend/` 폴더에서 아래 명령어로 서버를 실행해 주세요:\n```\npip install -r requirements.txt\nuvicorn main:app --reload\n```"
      );
    }
  }, [typing, step, profile, messages, pushAI, buildHistory]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    handleSend(input);
  };

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend(input);
    }
  };

  return (
    <div className="h-screen flex flex-col bg-background" style={{ fontFamily: "'Noto Sans KR', sans-serif" }}>

      {/* ── Welcome state ── */}
      {!hasMessages && (
        <div className="flex-1 flex flex-col items-center justify-center px-6">
          <div className="w-full max-w-xl flex flex-col items-center">
            {/* Logo */}
            <div className="mb-6 relative">
              <div className="absolute inset-0 bg-primary/20 blur-2xl rounded-full" />
              <div className="relative w-14 h-14 rounded-2xl bg-primary/15 border border-primary/30 flex items-center justify-center">
                <Leaf className="w-7 h-7 text-primary" />
              </div>
            </div>

            <h1 className="text-2xl font-bold text-foreground mb-2 text-center">건강기능식품 추천</h1>
            <p className="text-sm text-muted-foreground text-center mb-8 leading-relaxed">
              건강 고민을 말씀해 주세요.<br />
              나이·성별·기저질환·복용약·영양 상태를 파악한 뒤 맞춤 제품을 추천해 드립니다.
            </p>

            {/* Input */}
            <form onSubmit={handleSubmit} className="w-full relative">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKey}
                placeholder="어떤 건강 고민이 있으신가요?"
                rows={1}
                className="w-full px-5 py-4 pr-16 rounded-2xl bg-card border border-border text-foreground placeholder:text-muted-foreground text-sm resize-none focus:outline-none focus:border-primary/50 transition-colors leading-relaxed overflow-hidden"
              />
              <button
                type="submit"
                disabled={!input.trim()}
                className="absolute right-3 bottom-3 w-9 h-9 rounded-xl bg-primary text-primary-foreground flex items-center justify-center hover:bg-primary/85 transition-all disabled:opacity-25 disabled:cursor-not-allowed"
              >
                <Send className="w-4 h-4" />
              </button>
            </form>

            {/* Suggestion chips */}
            <div className="flex flex-wrap gap-2 mt-4 justify-center">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => handleSend(s)}
                  className="px-3 py-1.5 rounded-full border border-border bg-card text-xs text-muted-foreground hover:text-foreground hover:border-primary/30 transition-all"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── Chat state ── */}
      {hasMessages && (
        <>
          {/* Header */}
          <header className="shrink-0 flex items-center justify-center px-5 py-3.5 border-b border-border/60 bg-background/80 backdrop-blur-sm relative">
            <div className="flex items-center gap-2">
              <Leaf className="w-4 h-4 text-primary" />
              <span className="text-sm font-semibold text-foreground">건강기능식품 추천</span>
            </div>
            {step === "recommending" && (
              <button
                onClick={() => { setMessages([]); setStep(null); setProfile({}); }}
                className="absolute right-5 text-xs text-muted-foreground hover:text-foreground transition-colors"
              >
                새 대화
              </button>
            )}
          </header>

          {/* Messages */}
          <div className="flex-1 overflow-y-auto">
            <div className="max-w-2xl mx-auto px-5 py-6 space-y-6">
              {messages.map((m) =>
                m.role === "user"
                  ? <UserMessage key={m.id} message={m} />
                  : <AssistantMessage key={m.id} message={m} />
              )}
              {typing && <TypingIndicator />}
              <div ref={bottomRef} />
            </div>
          </div>

          {/* Input */}
          <div className="shrink-0 px-5 pb-5 pt-3 border-t border-border/60 bg-background/80 backdrop-blur-sm">
            <form onSubmit={handleSubmit} className="max-w-2xl mx-auto relative">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKey}
                placeholder={
                  getNextMissing(profile) === "ask_age_gender" ? "예: 35세 여성" :
                  getNextMissing(profile) === "ask_conditions" ? "예: 고혈압, 당뇨 / 없음" :
                  getNextMissing(profile) === "ask_medications" ? "예: 혈압약 / 없음" :
                  getNextMissing(profile) === "ask_nutrients" ? "예: 비타민D, 철분 / 모름" :
                  "추가 질문이나 다른 증상을 입력하세요..."
                }
                rows={1}
                disabled={typing}
                className="w-full px-4 py-3 pr-14 rounded-2xl bg-card border border-border text-foreground placeholder:text-muted-foreground text-sm resize-none focus:outline-none focus:border-primary/50 transition-colors overflow-hidden disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!input.trim() || typing}
                className="absolute right-3 bottom-2.5 w-8 h-8 rounded-xl bg-primary text-primary-foreground flex items-center justify-center hover:bg-primary/85 transition-all disabled:opacity-25 disabled:cursor-not-allowed"
              >
                <Send className="w-3.5 h-3.5" />
              </button>
            </form>
            <p className="text-center text-xs text-muted-foreground mt-2.5">
              이 추천은 의학적 진단이나 처방을 대체하지 않습니다
            </p>
          </div>
        </>
      )}
    </div>
  );
}
