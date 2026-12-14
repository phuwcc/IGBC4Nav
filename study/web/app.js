/* Offline study page: consent -> instructions -> 2 blocks x 6 situations (B / C precomputed
   decision trees) -> Likert after each block -> preference -> base64 result code.
   No server, no network requests. */
(function () {
  "use strict";
  var S = window.STUDY;
  var UNKNOWN = "__unknown__";
  var T = {
    vi: {
      brand: "Robot hỏi đường – khảo sát", other: "English",
      consentTitle: "Thông tin và đồng ý tham gia",
      consent: [
        "Bạn được mời tham gia một khảo sát ngắn (khoảng 10–15 phút) cho bài tập lớn môn Tương tác Người–Robot.",
        "Bạn sẽ đóng vai người yêu cầu một robot dẫn đường đến một địa điểm trong toà nhà và trả lời các câu hỏi làm rõ của robot.",
        "Không thu thập tên, email hay thông tin nhận dạng. Câu lệnh bạn gõ và các lựa chọn của bạn được lưu lại. Bạn tự đặt một mã tham gia bất kỳ (ví dụ: con-meo-42).",
        "Bạn có thể dừng bất cứ lúc nào; khi đó dữ liệu sẽ không được gửi.",
        "Dữ liệu chỉ dùng cho mục đích học tập và được báo cáo dưới dạng tổng hợp."
      ],
      agree: "Tôi đã đọc và đồng ý tham gia", codeLabel: "Mã tham gia (tự đặt, ẩn danh):",
      start: "Bắt đầu", instrTitle: "Hướng dẫn",
      instr: [
        "Bạn sẽ gặp 2 robot, mỗi robot 6 tình huống.",
        "Mỗi tình huống: sơ đồ tầng tô màu đích đến bí mật của bạn. Hãy gõ một câu yêu cầu robot đưa bạn đến đó, như cách bạn nói thường ngày (tiếng Anh, hoặc tiếng Việt nếu quen hơn).",
        "Hãy chỉ nói loại địa điểm (ví dụ “meeting room”), coi như bạn không biết tên chính thức của phòng.",
        "Robot có thể hỏi lại. Hãy xem sơ đồ và trả lời bằng các nút theo đích đến của bạn. Nếu không chắc, chọn “Tôi không biết”.",
        "Cuối mỗi tình huống, cho biết robot có chọn đúng nơi bạn muốn không.",
        "Sau mỗi robot có 3 câu hỏi đánh giá ngắn; cuối cùng chọn robot bạn thích hơn."
      ],
      cont: "Tiếp tục", robot: "Robot", situation: "Tình huống",
      yourTarget: "Đích đến bí mật của bạn:", youSay: "Yêu cầu của bạn với robot:",
      retype: "Tôi chưa hiểu bạn muốn đến loại địa điểm nào. Bạn thử nói rõ loại địa điểm nhé.", suggest: "Gợi ý: ",
      send: "Gửi lệnh", dontKnow: "Tôi không biết",
      goingTo: "Tôi sẽ đưa bạn đến: ", correctQ: "Đây có phải nơi bạn muốn đến không?",
      yes: "Đúng", no: "Không đúng",
      unresolved: "Xin lỗi, tôi chưa xác định được nơi bạn muốn đến. Bạn vui lòng chọn trực tiếp trên bản đồ.",
      nomatch: "Xin lỗi, tôi không tìm thấy địa điểm phù hợp.",
      next: "Tình huống tiếp theo",
      likertTitle: "Đánh giá", likertIntro: "Mức độ đồng ý của bạn với các nhận định sau về ",
      items: { annoy: "Các câu hỏi của robot gây phiền.",
               natural: "Các câu hỏi của robot tự nhiên và dễ hiểu.",
               efficient: "Robot xác định đích đến một cách hiệu quả." },
      anchorLo: "1 = Hoàn toàn không đồng ý", anchorHi: "7 = Hoàn toàn đồng ý",
      prefTitle: "Bạn thích robot nào hơn?", none: "Không có khác biệt",
      comment: "Góp ý thêm (không bắt buộc):",
      doneTitle: "Hoàn thành – cảm ơn bạn!",
      done: "Hãy sao chép mã kết quả bên dưới và dán vào Google Form mà người khảo sát đã gửi cho bạn.",
      copy: "Sao chép mã", copied: "Đã sao chép!", mapNote: "Sơ đồ minh hoạ (tạm thời)"
    },
    en: {
      brand: "Wayfinding robot – study", other: "Tiếng Việt",
      consentTitle: "Information and consent",
      consent: [
        "You are invited to a short study (about 10–15 minutes) for a Human–Robot Interaction course project.",
        "You will play a person asking a robot to guide you to a place in a building and answer the robot's clarifying questions.",
        "No names, emails or identifying data are collected. The requests you type and your choices are recorded. You choose any participant code (e.g. blue-cat-42).",
        "You may stop at any time; your data is then not submitted.",
        "Data are used for coursework only and reported in aggregate."
      ],
      agree: "I have read this and agree to take part", codeLabel: "Participant code (your choice, anonymous):",
      start: "Start", instrTitle: "Instructions",
      instr: [
        "You will meet 2 robots, 6 situations each.",
        "In each situation, the floor map highlights your secret destination. Type a request for the robot to take you there, the way you would normally say it.",
        "Only say what kind of place it is (e.g. “meeting room”), as if you did not know the room's official name.",
        "The robot may ask questions. Look at the map and answer with the buttons according to your destination. If unsure, choose “I don't know”.",
        "At the end of each situation, tell us whether the robot chose the place you wanted.",
        "After each robot there are 3 short rating questions; at the end, choose the robot you preferred."
      ],
      cont: "Continue", robot: "Robot", situation: "Situation",
      yourTarget: "Your secret destination:", youSay: "Your request to the robot:",
      retype: "I did not understand what kind of place you mean. Please name the kind of place.", suggest: "Hint: ",
      send: "Send command", dontKnow: "I don't know",
      goingTo: "I will take you to: ", correctQ: "Is this the place you wanted?",
      yes: "Yes", no: "No",
      unresolved: "Sorry, I could not determine where you want to go. Please pick it on the map.",
      nomatch: "Sorry, I could not find a matching place.",
      next: "Next situation",
      likertTitle: "Ratings", likertIntro: "How much do you agree with these statements about ",
      items: { annoy: "The robot's questions were annoying.",
               natural: "The robot's questions felt natural and easy to understand.",
               efficient: "The robot found my destination efficiently." },
      anchorLo: "1 = Strongly disagree", anchorHi: "7 = Strongly agree",
      prefTitle: "Which robot did you prefer?", none: "No difference",
      comment: "Comments (optional):",
      doneTitle: "Done – thank you!",
      done: "Please copy the result code below and paste it into the Google Form the researcher sent you.",
      copy: "Copy code", copied: "Copied!", mapNote: "Illustrative floor map (placeholder)"
    }
  };
  var lang = "vi";
  var app = document.getElementById("app");
  var state = { screen: "consent", code: "", block: 0, sit: 0 };
  var R = null; // result record
  var render = function () {};

  function t(k) { return T[lang][k]; }
  function el(tag, attrs, kids) {
    var e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") e.textContent = attrs[k];
      else if (k === "on") Object.keys(attrs.on).forEach(function (ev) { e.addEventListener(ev, attrs.on[ev]); });
      else e.setAttribute(k, attrs[k]);
    });
    (kids || []).forEach(function (c) { if (c) e.appendChild(c); });
    return e;
  }
  function fnv1a(s) {
    var h = 0x811c9dc5;
    for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
    return h >>> 0;
  }
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var x = Math.imul(a ^ (a >>> 15), 1 | a);
      x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(arr, rnd) {
    var a = arr.slice();
    for (var i = a.length - 1; i > 0; i--) { var j = Math.floor(rnd() * (i + 1)); var tmp = a[i]; a[i] = a[j]; a[j] = tmp; }
    return a;
  }
  // 2x2 Latin square over (condition order) x (set order): 4 groups.
  var GROUPS = [[["B", "S1"], ["C", "S2"]], [["C", "S1"], ["B", "S2"]],
                [["B", "S2"], ["C", "S1"]], [["C", "S2"], ["B", "S1"]]];

  // Links index.html?p=1, ?p=2, ... balance the four groups exactly; otherwise hash the code.
  var number = parseInt((/[?&]p=(\d+)/.exec(window.location.search) || [])[1], 10) || null;
  function setup(code) {
    var h = number ? number - 1 : fnv1a(code.trim().toLowerCase());
    var g = h % 4;
    var bOrder = S.b_orders[(h >>> 2) % S.b_orders.length];
    var blocks = GROUPS[g].map(function (cs, k) {
      var ids = S.sets[cs[1]];
      return { pos: k + 1, cond: cs[0], set: cs[1], b_order: cs[0] === "B" ? bOrder : null,
               order: shuffle(ids, mulberry32(fnv1a(code + "#" + k))), situations: [], likert: {} };
    });
    R = { v: 2, synthetic: false, code: code.trim(), number: number, group: g, b_order: bOrder,
          lang_start: lang, started: new Date().toISOString(), blocks: blocks,
          preference: null, comment: "" };
  }
  function sitById(id) { return S.situations.filter(function (s) { return s.id === id; })[0]; }

  function svgEl(tag, attrs, text) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (text !== undefined) e.textContent = text;
    return e;
  }
  // One floor. Rooms are grouped by wing and, inside a wing, by the landmark they are next to; the
  // landmark is drawn as a bar along its rooms, so both kinds of question can be answered from it.
  function floorMap(targetId) {
    var W = 3.7, H = 2.0, GAP = 0.15, BAR = 0.95;
    var svg = svgEl("svg", { viewBox: "0 0 42 19.5", role: "img", "aria-label": t("mapNote") });
    var order = ["reception", "entrance", "elevator", "stairs", "kitchen", "window"];
    function label(kind, v) { return S.labels[lang][kind][v].replace(/^(the|a|an) /, ""); }
    function room(p, x, y) {
      svg.appendChild(svgEl("rect", { x: x, y: y, width: W, height: H, rx: 0.2,
        "class": "room" + (p.id === targetId ? " target" : "") }));
      var i = p.name.lastIndexOf(" "), two = p.name.length > 11 && i > 0;
      (two ? [p.name.slice(0, i), p.name.slice(i + 1)] : [p.name]).forEach(function (line, k) {
        svg.appendChild(svgEl("text", { x: x + W / 2, y: y + (two ? 0.85 + k * 0.7 : 1.2),
          "text-anchor": "middle", "font-size": 0.49, "class": p.id === targetId ? "onTarget" : "" }, line));
      });
    }
    ["north", "south", "west", "east"].forEach(function (area) {
      var row = area === "north" || area === "south";
      var ps = S.places.filter(function (p) { return p.area === area; });
      ps.sort(function (a, b) { return order.indexOf(a.landmark) - order.indexOf(b.landmark); });
      var step = row ? W + GAP : H + GAP;
      var start = (row ? 21 : 9.75) - (ps.length * step) / 2;
      ps.forEach(function (p, k) {
        if (row) room(p, start + k * step, area === "north" ? 0.1 : 19.4 - H);
        else room(p, area === "west" ? 0.1 : 41.9 - W, start + k * step);
        var first = k === 0 || ps[k - 1].landmark !== p.landmark;
        if (!first) return;
        var n = ps.filter(function (o) { return o.landmark === p.landmark; }).length;
        var len = n * step - GAP, at = start + k * step, box, tx, ty;
        if (row) {
          box = { x: at, y: area === "north" ? H + 0.25 : 19.25 - H - BAR, width: len, height: BAR };
        } else {
          box = { x: area === "west" ? W + 0.25 : 41.75 - W - 3.6, y: at, width: 3.6, height: len };
        }
        tx = box.x + box.width / 2; ty = box.y + box.height / 2 + 0.2;
        box["class"] = "landmark"; box.rx = 0.2;
        svg.appendChild(svgEl("rect", box));
        svg.appendChild(svgEl("text", { x: tx, y: ty, "text-anchor": "middle", "font-size": 0.47,
          "class": "lm" }, label("landmark", p.landmark)));
      });
      var at = { north: [21, 4.6], south: [21, 15.4], west: [11.4, 9.9], east: [30.6, 9.9] }[area];
      svg.appendChild(svgEl("text", { x: at[0], y: at[1], "text-anchor": "middle", "font-size": 0.8,
        "class": "wing" }, label("area", area)));
    });
    return el("div", {}, [el("div", { class: "map" }, [svg]), el("div", { class: "muted", text: t("mapNote") })]);
  }
  // Same normalisation as clarify_nav.grounding.normalize.
  function norm(s) {
    return (" " + s.replace(/[đĐ]/g, "d").normalize("NFKD").replace(/[\u0300-\u036f]/g, "")
      .toLowerCase().replace(/'/g, "").replace(/[^a-z0-9]+/g, " ") + " ").replace(/ +/g, " ");
  }

  // ------------------------------------------------------------------ screens
  function consent() {
    var cb = el("input", { type: "checkbox", id: "agree" });
    var code = el("input", { type: "text", id: "code", autocomplete: "off", value: state.code });
    var btn = el("button", { type: "button", text: t("start"), disabled: "disabled" });
    function upd() { state.code = code.value; if (cb.checked && code.value.trim().length >= 3) btn.removeAttribute("disabled"); else btn.setAttribute("disabled", "disabled"); }
    cb.addEventListener("change", upd); code.addEventListener("input", upd);
    btn.addEventListener("click", function () { setup(code.value); state.screen = "instr"; render(); });
    return el("div", { class: "card" }, [
      el("h1", { text: t("consentTitle") }),
      el("ul", {}, t("consent").map(function (s) { return el("li", { text: s }); })),
      el("p", {}, [cb, el("label", { for: "agree", text: " " + t("agree") })]),
      el("p", {}, [el("label", { for: "code", text: t("codeLabel") }), el("br"), code]),
      btn]);
  }
  function instr() {
    return el("div", { class: "card" }, [
      el("h1", { text: t("instrTitle") }),
      el("ol", {}, t("instr").map(function (s) { return el("li", { text: s }); })),
      el("button", { type: "button", text: t("cont"), on: { click: function () { state.screen = "sit"; render(); } } })]);
  }
  function situation() {
    var blk = R.blocks[state.block];
    var sid = blk.order[state.sit];
    var s = sitById(sid);
    var tree = blk.cond === "C" ? s.trees.C : s.trees.B[blk.b_order];
    var rec = { id: s.id, cond: blk.cond, set: blk.set, b_order: blk.b_order, pos: state.sit + 1,
                answers: [], turns: 0, n_wrong: 0, n_unknown: 0, outcome: null, goal: null,
                correct: null, confirm: null, time_ms: null };
    var t0 = null;
    var chat = el("div", { class: "chat" });
    var actions = el("div", { class: "row" });
    function say(who, text) { chat.appendChild(el("div", { class: "bubble " + who, text: text })); }
    function step(node) {
      actions.innerHTML = "";
      if (node.type === "ask") {
        say("robot", node["text_" + lang]);
        node.options.forEach(function (o) {
          actions.appendChild(el("button", { type: "button", text: o[lang], on: { click: function () { answer(node, o.value, o[lang]); } } }));
        });
        actions.appendChild(el("button", { type: "button", class: "ghost", text: t("dontKnow"), on: { click: function () { answer(node, null, t("dontKnow")); } } }));
        return;
      }
      rec.time_ms = Math.round(performance.now() - t0);
      rec.outcome = node.type;
      if (node.type === "goal") {
        rec.goal = node.goal; rec.correct = node.goal === s.target;
        say("robot", t("goingTo") + node[lang] + ". " + t("correctQ"));
        [["yes", true], ["no", false]].forEach(function (p) {
          actions.appendChild(el("button", { type: "button", class: p[1] ? "" : "ghost", text: t(p[0]), on: { click: function () { rec.confirm = p[1]; finish(); } } }));
        });
      } else {
        say("robot", node.type === "unresolved" ? t("unresolved") : t("nomatch"));
        actions.appendChild(el("button", { type: "button", text: t("cont"), on: { click: finish } }));
      }
    }
    function answer(node, value, label) {
      say("user", label);
      rec.turns += 1;
      var truth = s.target_attrs[node.attr];
      rec.answers.push({ attr: node.attr, value: value, truth: truth });
      if (value === null) rec.n_unknown += 1; else if (value !== truth) rec.n_wrong += 1;
      step(node.children[value === null ? UNKNOWN : value]);
    }
    function finish() {
      blk.situations.push(rec);
      state.sit += 1;
      if (state.sit >= blk.order.length) { state.sit = 0; state.screen = "likert"; }
      render();
    }
    var box = el("input", { type: "text", id: "cmd", autocomplete: "off", maxlength: "200", "aria-label": t("youSay") });
    var send = el("button", { type: "button", text: t("send") });
    rec.typed = ""; rec.typed_tries = 0;
    function submit() {
      var text = box.value.trim();
      if (!text) return;
      rec.typed_tries += 1;
      rec.typed = rec.typed ? rec.typed + " || " + text : text;
      say("user", text);
      var n = norm(text);
      if (!s.keywords.some(function (k) { return n.indexOf(" " + k + " ") >= 0 || n.indexOf(" " + k + "s ") >= 0; })) {
        say("robot", t("retype") + (rec.typed_tries > 1 ? " " + t("suggest") + "“" + s.command + "”." : ""));
        box.value = ""; box.focus();
        return;
      }
      send.setAttribute("disabled", "disabled"); box.setAttribute("disabled", "disabled");
      t0 = performance.now();
      step(tree);
    }
    send.addEventListener("click", submit);
    box.addEventListener("keydown", function (e) { if (e.key === "Enter") submit(); });
    return el("div", { class: "card" }, [
      el("div", { class: "progress", text: t("robot") + " " + blk.pos + " · " + t("situation") + " " + (state.sit + 1) + "/" + blk.order.length }),
      el("p", { class: "target-line" }, [document.createTextNode(t("yourTarget") + " "), el("strong", { text: s["target_" + lang] })]),
      floorMap(s.target),
      el("label", { for: "cmd", text: t("youSay") }), el("div", { class: "row" }, [box, send]), chat, actions]);
  }
  function likert() {
    var blk = R.blocks[state.block];
    var btn = el("button", { type: "button", text: t("cont"), disabled: "disabled" });
    var items = Object.keys(T.vi.items);
    function upd() { if (items.every(function (k) { return blk.likert[k]; })) btn.removeAttribute("disabled"); }
    var groups = items.map(function (k) {
      var scale = el("div", { class: "scale", role: "radiogroup", "aria-label": t("items")[k] });
      for (var v = 1; v <= 7; v++) {
        (function (v) {
          var id = "lk_" + k + "_" + v;
          var inp = el("input", { type: "radio", name: "lk_" + k, id: id, value: String(v) });
          inp.addEventListener("change", function () { blk.likert[k] = v; upd(); });
          scale.appendChild(el("label", { for: id }, [inp, document.createTextNode(String(v))]));
        })(v);
      }
      return el("div", { class: "likert" }, [el("div", { text: t("items")[k] }), scale,
        el("div", { class: "anchors" }, [el("span", { text: t("anchorLo") }), el("span", { text: t("anchorHi") })])]);
    });
    btn.addEventListener("click", function () {
      state.block += 1;
      state.screen = state.block >= R.blocks.length ? "pref" : "sit";
      render();
    });
    return el("div", { class: "card" }, [el("h2", { text: t("likertTitle") + " – " + t("robot") + " " + blk.pos }),
      el("p", { class: "muted", text: t("likertIntro") + t("robot") + " " + blk.pos + "." })].concat(groups).concat([btn]));
  }
  function pref() {
    var com = el("textarea", { id: "comment", maxlength: "500" });
    var row = el("div", { class: "row" });
    [["1", t("robot") + " 1"], ["2", t("robot") + " 2"], ["none", t("none")]].forEach(function (p) {
      row.appendChild(el("button", { type: "button", class: p[0] === "none" ? "ghost" : "", text: p[1], on: { click: function () {
        R.preference = p[0];
        R.pref_cond = p[0] === "none" ? "none" : R.blocks[Number(p[0]) - 1].cond;
        R.comment = com.value.slice(0, 500);
        R.finished = new Date().toISOString(); R.lang_end = lang;
        state.screen = "done"; render(); } } }));
    });
    return el("div", { class: "card" }, [el("h2", { text: t("prefTitle") }), row,
      el("p", {}, [el("label", { for: "comment", text: t("comment") })]), com]);
  }
  function encode(obj) {
    var bytes = new TextEncoder().encode(JSON.stringify(obj));
    var bin = ""; bytes.forEach(function (b) { bin += String.fromCharCode(b); });
    return btoa(bin);
  }
  function done() {
    var code = encode(R);
    var ta = el("textarea", { readonly: "readonly", "aria-label": "result code" });
    ta.value = code;
    var btn = el("button", { type: "button", text: t("copy") });
    btn.addEventListener("click", function () {
      ta.select();
      var ok = function () { btn.textContent = t("copied"); };
      if (navigator.clipboard) navigator.clipboard.writeText(code).then(ok, function () { document.execCommand("copy"); ok(); });
      else { document.execCommand("copy"); ok(); }
    });
    return el("div", { class: "card" }, [el("h1", { text: t("doneTitle") }), el("p", { text: t("done") }), ta, el("div", { class: "row" }, [btn])]);
  }

  var screens = { consent: consent, instr: instr, sit: situation, likert: likert, pref: pref, done: done };
  render = function () {
    document.documentElement.lang = lang;
    document.querySelectorAll("[data-t]").forEach(function (n) { n.textContent = t(n.getAttribute("data-t")); });
    document.getElementById("langBtn").textContent = t("other");
    app.innerHTML = "";
    app.appendChild(screens[state.screen]());
    window.scrollTo(0, 0);
  };
  document.getElementById("langBtn").addEventListener("click", function () {
    lang = lang === "vi" ? "en" : "vi";
    if (state.screen === "sit") {  // restart the current situation in the new language
      R.blocks[state.block].lang_switched = true;
    }
    render();
  });
  window.__studyDebug = { fnv1a: fnv1a, GROUPS: GROUPS, encode: encode };
  render();
})();
