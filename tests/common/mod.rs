//! Helpers shared by the integration tests.

/// Declares one test per backend for the specified functions.
#[macro_export]
macro_rules! declare_tests {
    (backends: $backends:tt, functions: [$($function:ident),+ $(,)?] $(,)?) => {
        $(
            $crate::declare_tests!(@function $function $backends);
        )+
    };
    (@function $function:ident [$($backend:ident),+ $(,)?]) => {
        #[doc = concat!("Runs `", stringify!($function), "` on each of its backends.")]
        mod $function {
            // Marks the function as used on targets where none of its backends exist.
            #[allow(unused)]
            use super::$function as _;

            $(
                $crate::declare_tests!(@backend $backend $function);
            )+
        }
    };
    (@backend wasmtime_runtime_layer $function:ident) => {
        $crate::declare_tests!(
            @test
            #[cfg(not(target_arch = "wasm32"))]
            wasmtime, wasmtime_runtime_layer, $function
        );
    };
    (@backend wasmer_runtime_layer $function:ident) => {
        $crate::declare_tests!(
            @test
            #[cfg(not(target_arch = "wasm32"))]
            wasmer, wasmer_runtime_layer, $function
        );
    };
    (@backend wasmi_runtime_layer $function:ident) => {
        $crate::declare_tests!(
            @test
            wasmi, wasmi_runtime_layer, $function
        );
    };
    (@backend js_wasm_runtime_layer $function:ident) => {
        $crate::declare_tests!(
            @test
            #[cfg(target_arch = "wasm32")]
            js_wasm, js_wasm_runtime_layer, $function
        );
    };
    (@test $(#[cfg($cfg:meta)])? $name:ident, $backend:ident, $function:ident) => {
        /// Delegates to the inner test.
        $(#[cfg($cfg)])?
        #[cfg_attr(not(target_arch = "wasm32"), test)]
        #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
        fn $name() {
            super::$function(&::wasm_runtime_layer::Engine::new(
                $backend::Engine::default(),
            ))
        }
    };
}
