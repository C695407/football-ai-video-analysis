/* Replaceable display copy for the static brand site.
   Keep the same words in the HTML so the pages still read if this file
   does not run. Do not put a public domain in this file. */
(function () {
  var brand = {
    name: "哲诚",
    nameEn: "Zhecheng",
    product: "哲诚足球 AI 平台",
    tagline: "电视转播比赛的分析在客户本机完成。视频不上传，云端不做 AI 计算。"
  };
  var pageNames = {
    home: "",
    product: "产品",
    about: "关于",
    start: "进入分析",
    download: "安装包"
  };

  function apply() {
    var nodes = document.querySelectorAll("[data-brand]");
    for (var i = 0; i < nodes.length; i++) {
      var key = nodes[i].getAttribute("data-brand");
      if (Object.prototype.hasOwnProperty.call(brand, key) && brand[key]) {
        nodes[i].textContent = brand[key];
      }
    }
    var titleNode = document.querySelector("title[data-brand-title]");
    if (!titleNode) {
      return;
    }
    var page = titleNode.getAttribute("data-brand-title");
    var prefix = Object.prototype.hasOwnProperty.call(pageNames, page) ? pageNames[page] : "";
    titleNode.textContent = prefix ? prefix + " · " + brand.product : brand.product;
  }

  window.ZHECHENG_BRAND = brand;
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", apply);
  } else {
    apply();
  }
})();
