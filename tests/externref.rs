//! tests [`ExternRef`] behavior across backends. [`ExternRef`] should behave as a cloneable handle that releases its resources on drop (or not at all).

mod common;

use std::sync::{Arc, Mutex};

use wasm_runtime_layer::{
    backend::WasmEngine, AsContext, Engine, Extern, ExternRef, Func, FuncType, Global, Imports,
    Instance, Module, Ref, RefType, Store, Table, TableType, Val, ValType,
};

declare_tests! {
    backends: [
        wasmtime_runtime_layer,
        wasmer_runtime_layer,
        wasmi_runtime_layer,
        // js_wasm_runtime_layer does not support externref yet
    ],
    functions: [
        passes_through_calls,
        globals,
        tables,
        dropped_with_the_store,
    ],
}

// Only wasmtime can reclaim a value before its store is dropped.
declare_tests! {
    backends: [wasmtime_runtime_layer],
    functions: [reclaimed_after_use],
}

/// A null [`ExternRef`].
const NULL: Val = Val::ExternRef(None);

/// A module that passes [`ExternRef`]s through wasm and a host function.
const WAT: &str = r#"
(module
    (import "host" "swap"
        (func $swap (param $first externref) (param $second externref)
            (result externref externref)))
    (func (export "id") (param $value externref) (result externref)
        local.get $value)
    (func (export "swap_in_host") (param $first externref) (param $second externref)
        (result externref externref)
        local.get $first
        local.get $second
        call $swap))
"#;

/// The [`ExternRef`] most recently saved by the host `swap` function.
type Saved = Arc<Mutex<Option<ExternRef>>>;

/// Dropping the store drops the wrapped values.
fn dropped_with_the_store(engine: &Engine<impl WasmEngine>) {
    let mut store = Store::new(engine, ());
    let value = Arc::new(());
    let live = Arc::downgrade(&value);
    ExternRef::new(&mut store, value);
    drop(store);
    assert!(live.upgrade().is_none());
}

/// Globals can hold, replace and clear an [`ExternRef`].
fn globals(engine: &Engine<impl WasmEngine>) {
    let mut store = Store::new(engine, ());
    let first = Val::ExternRef(Some(ExternRef::new(&mut store, 1u32)));
    let second = Val::ExternRef(Some(ExternRef::new(&mut store, 2u32)));
    let global = Global::new(&mut store, first, true);

    let Val::ExternRef(Some(value)) = global.get(&mut store) else {
        unreachable!()
    };
    assert_eq!(*value.downcast::<u32, _, _>(store.as_context()).unwrap(), 1);
    global.set(&mut store, second).unwrap();
    let Val::ExternRef(Some(value)) = global.get(&mut store) else {
        unreachable!()
    };
    assert_eq!(*value.downcast::<u32, _, _>(store.as_context()).unwrap(), 2);
    global.set(&mut store, NULL).unwrap();
    assert!(matches!(global.get(&mut store), Val::ExternRef(None)));
}

/// References pass through wasm and host functions, can be passed back in, and
/// stay valid when a host function keeps a clone.
fn passes_through_calls(engine: &Engine<impl WasmEngine>) {
    let mut store = Store::new(engine, ());
    let (instance, saved) = instantiate(engine, &mut store);
    let swap = instance
        .get_export(&store, "swap_in_host")
        .unwrap()
        .into_func()
        .unwrap();
    let inputs = [
        Val::ExternRef(Some(ExternRef::new(&mut store, 1u32))),
        Val::ExternRef(Some(ExternRef::new(&mut store, 2u32))),
    ];

    let mut swapped = [NULL, NULL];
    swap.call(&mut store, &inputs, &mut swapped).unwrap();
    let mut results = [NULL, NULL];
    swap.call(&mut store, &swapped, &mut results).unwrap();

    for (result, expected) in results.iter().zip([1, 2]) {
        let Val::ExternRef(Some(result)) = result else {
            unreachable!()
        };
        let value = result.downcast::<u32, _, _>(store.as_context()).unwrap();
        assert_eq!(*value, expected);
    }

    // The host function last received the value that was swapped to the front.
    let saved = saved.lock().unwrap().clone().unwrap();
    let value = saved.downcast::<u32, _, _>(store.as_context()).unwrap();
    assert_eq!(*value, 2);
}

/// Values that passed through a call, a global and a table are reclaimed once
/// nothing refers to them.
fn reclaimed_after_use(engine: &Engine<impl WasmEngine>) {
    let mut store = Store::new(engine, ());
    let (instance, _) = instantiate(engine, &mut store);
    let id = instance
        .get_export(&store, "id")
        .unwrap()
        .into_func()
        .unwrap();
    let global = Global::new(&mut store, NULL, true);
    let ty = TableType::new(RefType::ExternRef, 1, None);
    let table = Table::new(&mut store, ty, Ref::ExternRef(None)).unwrap();

    let mut live = Vec::new();
    {
        let mut tracked_ref = || {
            let value = Arc::new(());
            live.push(Arc::downgrade(&value));
            ExternRef::new(&mut store, value)
        };
        let argument = tracked_ref();
        let in_global = tracked_ref();
        let in_table = tracked_ref();

        let mut results = [NULL];
        id.call(&mut store, &[Val::ExternRef(Some(argument))], &mut results)
            .unwrap();
        global
            .set(&mut store, Val::ExternRef(Some(in_global)))
            .unwrap();
        global.get(&mut store);
        table
            .set(&mut store, 0, Ref::ExternRef(Some(in_table)))
            .unwrap();
        table.get(&mut store, 0);
    }
    global.set(&mut store, NULL).unwrap();
    table.set(&mut store, 0, Ref::ExternRef(None)).unwrap();

    // Allocating many references makes wasmtime collect garbage.
    for _ in 0..1_000_000 {
        ExternRef::new(&mut store, ());
    }
    assert!(live.iter().all(|live| live.upgrade().is_none()));
}

/// Tables can be filled, grown, read and written with [`ExternRef`]s.
fn tables(engine: &Engine<impl WasmEngine>) {
    let mut store = Store::new(engine, ());
    let first = Ref::ExternRef(Some(ExternRef::new(&mut store, 1u32)));
    let second = Ref::ExternRef(Some(ExternRef::new(&mut store, 2u32)));
    let ty = TableType::new(RefType::ExternRef, 1, None);
    let table = Table::new(&mut store, ty, first).unwrap();

    table.grow(&mut store, 1, second.clone()).unwrap();
    for (index, expected) in [(0, 1), (1, 2)] {
        let Some(Ref::ExternRef(Some(element))) = table.get(&mut store, index) else {
            unreachable!()
        };
        let value = element.downcast::<u32, _, _>(store.as_context()).unwrap();
        assert_eq!(*value, expected);
    }
    table.set(&mut store, 0, second).unwrap();
    let Some(Ref::ExternRef(Some(element))) = table.get(&mut store, 0) else {
        unreachable!()
    };
    assert_eq!(
        *element.downcast::<u32, _, _>(store.as_context()).unwrap(),
        2
    );
    assert!(table.get(&mut store, 2).is_none());
}

/// Instantiate [`WAT`]. The host `swap` function saves its first argument.
fn instantiate<E: WasmEngine>(engine: &Engine<E>, store: &mut Store<(), E>) -> (Instance, Saved) {
    let module = Module::new(engine, &wat::parse_str(WAT).unwrap()).unwrap();
    let saved = Saved::default();
    let saved_by_host = saved.clone();
    let ty = FuncType::new([ValType::ExternRef; 2], [ValType::ExternRef; 2]);
    let swap = Func::new(&mut *store, ty, move |_, args, results| {
        if let Val::ExternRef(first) = &args[0] {
            *saved_by_host.lock().unwrap() = first.clone();
        }
        results[0] = args[1].clone();
        results[1] = args[0].clone();
        Ok(())
    });
    let mut imports = Imports::default();
    imports.define("host", "swap", Extern::Func(swap));
    (Instance::new(store, &module, &imports).unwrap(), saved)
}
