// The spike sorting helper in neuromap: its own screen from the start screen, sharing nothing with the CCG views.
import { register } from "../../src/ext";
import { Helper } from "./Helper";
import "./helper.css";

register({ id: "spikesort", launch: { label: "spike sorting helper", Screen: Helper } });
