// Show the Experiment's "RT-DETR" fieldset (multi-scale training) only while a
// live row of the models inline is set to an RT-DETR arch, or while the box is
// already ticked, so an experiment that drops its RT-DETR model can still untick
// it. The console's copy is ExperimentAdmin.console_form_rules.
//
// Vanilla JS on purpose, matching experiment_model_form.js.
(function () {
    "use strict";

    // Keep in step with ExperimentAdmin.RTDETR_ARCHS.
    var RTDETR_ARCHS = ["rtdetr", "rtdetr_gun"];
    var ARCH_NAME = /^models-\d+-arch$/;

    function hasRtdetr() {
        var selects = document.querySelectorAll('select[name^="models-"][name$="-arch"]');
        for (var i = 0; i < selects.length; i++) {
            var select = selects[i];
            if (!ARCH_NAME.test(select.name)) {
                continue;  // the hidden __prefix__ template row
            }
            var row = select.closest(".inline-related");
            var del = row && row.querySelector('input[name$="-DELETE"]');
            if (del && del.checked) {
                continue;
            }
            if (RTDETR_ARCHS.indexOf(select.value) !== -1) {
                return true;
            }
        }
        return false;
    }

    function sync() {
        var box = document.getElementById("id_multi_scale");
        if (!box) {
            return;
        }
        var fieldset = box.closest("fieldset");
        if (fieldset) {
            fieldset.style.display = hasRtdetr() || box.checked ? "" : "none";
        }
    }

    function init() {
        document.addEventListener("change", function (event) {
            var name = event.target && event.target.name;
            if (name && (ARCH_NAME.test(name) || /^models-\d+-DELETE$/.test(name))) {
                sync();
            }
        });
        document.addEventListener("formset:added", sync);
        document.addEventListener("formset:removed", sync);
        sync();
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
