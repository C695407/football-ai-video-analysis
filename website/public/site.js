/* Small interactions for the static site. Pages still work if this file
   does not run: links, tabs, and commands are in the HTML. */
(function () {
  function copyText(button) {
    var id = button.getAttribute("data-copy-target");
    var node = id ? document.getElementById(id) : null;
    if (!node || !navigator.clipboard || !navigator.clipboard.writeText) {
      button.textContent = "请手动选择";
      return;
    }
    var original = button.textContent;
    navigator.clipboard.writeText(node.innerText).then(function () {
      button.textContent = "已复制";
      window.setTimeout(function () {
        button.textContent = original;
      }, 1600);
    }, function () {
      button.textContent = "请手动选择";
    });
  }

  var buttons = document.querySelectorAll("[data-copy-target]");
  for (var i = 0; i < buttons.length; i++) {
    buttons[i].addEventListener("click", function (event) {
      copyText(event.currentTarget);
    });
  }
})();
