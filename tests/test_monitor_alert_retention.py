from ai_hub.monitoring import AlertManager

def test_alert_history_bounded_and_handler_list_not_aliased():
    handlers=[]
    manager=AlertManager(handlers,max_alerts=2)
    seen=[]
    manager.add_handler(seen.append)
    assert handlers==[]
    for i in range(4):
        manager.trigger_alert(str(i))
    assert len(seen)==4
    assert [a["message"] for a in manager.get_alerts()]==["2","3"]
    manager.get_alerts().clear()
    assert len(manager.get_alerts())==2
