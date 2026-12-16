#!/usr/bin/env node
import { aqMain } from "../cli.js";

process.exitCode = await aqMain(process.argv.slice(2));
