//! Tests calling an exported function on every backend.

mod common;

use wasm_runtime_layer::{backend::WasmEngine, Engine, Imports, Instance, Module, Store, Val};

declare_tests! {
    backends: [
        wasmtime_runtime_layer,
        wasmer_runtime_layer,
        wasmi_runtime_layer,
        js_wasm_runtime_layer,
    ],
    functions: [
        add_one,
    ],
}

/// Calls a wasm function that adds one to its argument.
fn add_one(engine: &Engine<impl WasmEngine>) {
    let mut store = Store::new(engine, ());

    // 2. Create modules and instances, similar to other runtimes
    let module_bin = wat::parse_str(
        r#"
        (module
        (type $t0 (func (param i32) (result i32)))
        (func $add_one (export "add_one") (type $t0) (param $p0 i32) (result i32)
            local.get $p0
            i32.const 1
            i32.add))
        "#,
    )
    .unwrap();

    let module = Module::new(engine, &module_bin).unwrap();
    let instance = Instance::new(&mut store, &module, &Imports::default()).unwrap();

    let add_one = instance
        .get_export(&store, "add_one")
        .unwrap()
        .into_func()
        .unwrap();

    let mut result = [Val::I32(0)];
    add_one
        .call(&mut store, &[Val::I32(42)], &mut result)
        .unwrap();

    assert_eq!(result[0], Val::I32(43));
}
